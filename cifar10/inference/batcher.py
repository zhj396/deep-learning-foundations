# -*- coding: utf-8 -*-
"""
Dynamic batching queue for the inference service.

Merges items from concurrent requests (and multi-image requests) into single
backend calls. Backend-agnostic: wraps any predict_fn(batch) -> probabilities.

Robustness contract:
- The worker records inference exceptions and output-count mismatches on
  each affected item and sets their events.
- Each item receives one terminal result, error, or timeout under the queue lock.
- The first submission sets a deadline that subsequent submissions can reuse.
- submit() enqueues a list of items atomically so images from one request can
  share a backend call.
"""

import logging
import threading
from time import monotonic, sleep
from traceback import format_exc
from typing import Callable, List, Optional

import numpy as np

logger = logging.getLogger("inference")


class RequestItem:
    """One image waiting for (or carrying) its prediction."""

    __slots__ = ("img", "filename", "result", "error", "event", "deadline")

    def __init__(self, img: np.ndarray, filename: str):
        self.img = img
        self.filename = filename
        self.result: Optional[np.ndarray] = None
        self.error: Optional[Exception] = None
        self.event = threading.Event()
        self.deadline = float("inf")


class DynamicBatcher:
    """Batches RequestItems from concurrent clients into single predict calls."""

    def __init__(self, predict_fn: Callable[[np.ndarray], np.ndarray],
                 max_batch_size: int = 32,
                 poll_interval_s: float = 0.005,
                 wait_timeout_s: float = 30.0):
        self.predict_fn = predict_fn
        self.max_batch_size = max_batch_size
        self.poll_interval_s = poll_interval_s
        self.wait_timeout_s = wait_timeout_s
        self._queue: List[RequestItem] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker, daemon=True,
                                        name="dynamic-batcher")
        self._thread.start()

    def submit(self, items: List[RequestItem], *, deadline: Optional[float] = None) -> float:
        """Enqueue items and return the deadline shared by their request."""
        with self._lock:
            if deadline is None:
                deadline = monotonic() + self.wait_timeout_s
            for item in items:
                item.deadline = deadline
            self._queue.extend(items)
        return deadline

    def wait(self, item: RequestItem) -> np.ndarray:
        """Wait for the prediction within the item's remaining time budget."""
        remaining = min(self.wait_timeout_s, max(0.0, item.deadline - monotonic()))
        if not item.event.wait(remaining):
            with self._lock:
                if not item.event.is_set():
                    try:
                        self._queue.remove(item)
                    except ValueError:
                        pass
                    item.error = self.timeout_error(item.filename)
                    item.event.set()
        if item.error is not None:
            raise item.error
        return item.result

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def timeout_error(self, filename: str) -> TimeoutError:
        return TimeoutError(
            f"Prediction for {filename} timed out after {self.wait_timeout_s}s"
        )

    def _finished_or_expired(self, item: RequestItem, now: float) -> bool:
        """Check terminal state and expire overdue items while holding the queue lock."""
        if item.event.is_set():
            return True
        if now < item.deadline:
            return False
        item.error = self.timeout_error(item.filename)
        item.event.set()
        return True

    def _process_next_batch(self) -> bool:
        """Process one queued batch and release its temporary references on return."""
        with self._lock:
            if not self._queue:
                return False
            batch = self._queue[: self.max_batch_size]
            self._queue = self._queue[self.max_batch_size:]
            started_at = monotonic()
            batch = [
                item for item in batch if not self._finished_or_expired(item, started_at)
            ]

        if not batch:
            return True

        try:
            preds = self.predict_fn(np.vstack([item.img for item in batch]))
            if len(preds) != len(batch):
                raise ValueError(f"Expected {len(batch)} predictions, got {len(preds)}")
        except Exception as e:
            finished_at = monotonic()
            # Log records carry traceback text without retaining the batch's stack frames.
            logger.error(
                "Batch inference failed for %d item(s)\n%s", len(batch), format_exc().rstrip(),
            )
            with self._lock:
                for item in batch:
                    if not self._finished_or_expired(item, finished_at):
                        item.error = RuntimeError(f"Batch inference failed: {e}")
                        item.event.set()
            return True

        finished_at = monotonic()
        with self._lock:
            for item, pred in zip(batch, preds):
                if not self._finished_or_expired(item, finished_at):
                    item.result = pred
                    item.event.set()
        return True

    def _worker(self) -> None:
        while True:
            # Short sleep lets items from concurrent requests accumulate
            sleep(self.poll_interval_s)
            while self._process_next_batch():
                pass
