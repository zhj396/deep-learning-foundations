"""BLEU-driven training controller.

Every `bleu_interval` epochs the ranks decode strided shards of a fixed
slice of the validation split and rank 0 computes corpus BLEU over the
union. The controller reacts to stagnation:

- gain over best > bleu_min_delta -> reset counters, record new best
- every missed eval              -> halve the LR scale (floor
                                   cfg.lr_min_scale), applied inside
                                   NoamOpt.rate() via set_lr_scale, but
                                   not while the Noam ramp is still
                                   climbing (warmup gate, below)
- 2+ consecutive misses AND a validation-loss record  -> halve label
                                   smoothing (floor cfg.ls_floor)
- cfg.patience_epochs without a new best -> early stop

Two counters, two clocks. Patience counts EPOCHS, so an early stop lands
the same way whatever `bleu_interval` happens to be; the probe counters
count evaluations, so a decay cannot fire twice inside one epoch. Counting
patience in evaluations instead makes it interval-scaled -- at
`bleu_interval=2` a patience of 8 is a 16-epoch hold-off, and once the
probe has frozen those epochs do nothing but agree with the answer it
already gave.

The LR decay is gated on the ramp because scale and step do not mean the
same thing during warmup: the step LR is climbing by construction, so a
miss there is not evidence that the plateau scale is too high, and halving
the ramp caps the peak the schedule has not reached yet instead of cutting
a plateau. One run took its first halving from a single probe that
misfired to 26.80 at epoch 4 of a 7.75-epoch warmup (valid loss still
setting records that epoch) and never climbed above 3.6e-4 afterwards --
below the 7e-4 the same schedule reaches at step 4000. The decision is
dropped, not deferred: a plateau banked during the ramp is cleared rather
than fired blind at the first post-warmup probe, when the conditions that
produced it no longer hold. Patience and the LS gate keep ticking
throughout; only the LR lever waits for the ramp.

The minimum-gain threshold exists because corpus BLEU over a few hundred
sentences wobbles; measured on a fixed sentence set the wobble is tiny (the
probe reproduced to four significant digits across seven consecutive
evaluations of a converged model), so the floor only has to be above
zero -- but see the LS gate below, which is where the noise actually bites.

Label smoothing is decayed on evidence, not on a timer: a plateau in the
probe says the metric stopped responding, not that the regularisation is
what is holding it back. That claim is only worth testing while validation
loss is still setting records -- if the loss has also stalled, the LR is the
only remaining lever and smoothing is left alone. Going 0.1 -> 0.006 over
one run, because a timer said so, was 3/4 of the way to no smoothing at
all, which is a change to the model's objective smuggled in behind a metric
that could not see it.

The state dict is broadcast to all ranks in a single collective so DDP
workers stay in lockstep. The pure update logic (everything except
broadcast_bleu_state) is unit-tested without a process group.
"""

import logging
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

STATE_KEYS = (
    "best", "no_improve", "plateau", "epochs_since_best",
    "label_smoothing", "lr_scale", "best_val_loss",
)

# Smallest validation-loss gain treated as a record. The probe needs a noise
# floor (bleu_min_delta); the loss is a mean over the whole split, so a much
# tighter one is enough here.
VAL_LOSS_EPS = 1e-4


def default_bleu_state(cfg) -> Dict[str, Any]:
    return {
        "best": -1.0,
        "no_improve": 0,
        "plateau": 0,
        "epochs_since_best": 0,
        "label_smoothing": cfg.label_smoothing,
        "lr_scale": 1.0,
        "best_val_loss": float("inf"),
    }


def update_bleu_state(
    state: Dict[str, Any],
    bleu: float,
    cfg,
    val_loss: Optional[float] = None,
    warmup_complete: bool = True,
) -> bool:
    """React to one probe. Mutates `state` in place; True if `bleu` is a new best.

    `val_loss` is the validation loss of the epoch the probe ran in, compared
    against the best value seen at *previous* probes; passing it is what lets
    the label-smoothing decay be gated on evidence (see the module
    docstring). Omitting it disables that decay.

    `warmup_complete` is False while the Noam ramp is still climbing, i.e.
    `scheduler.get_step() < scheduler.warmup`. A miss then still records
    stagnation but leaves `lr_scale` alone (see the module docstring). The
    default True keeps the ungated behaviour for callers that do not track
    the ramp.
    """
    improved = bleu > state["best"] + cfg.bleu_min_delta
    loss_record = val_loss is not None and val_loss < state["best_val_loss"] - VAL_LOSS_EPS

    if improved:
        state["best"] = bleu
        state["no_improve"] = 0
        state["plateau"] = 0
        state["epochs_since_best"] = 0
        logger.info("[BLEU] New best: %.2f", bleu)
    else:
        state["no_improve"] += 1
        state["plateau"] += 1
        logger.info(
            "[BLEU] No improvement (%d epochs since best %.2f, patience %d)",
            state["epochs_since_best"], state["best"], cfg.patience_epochs,
        )

    # halve the LR scale on every missed eval (floored at cfg.lr_min_scale),
    # except while the ramp is still climbing. A plateau banked during the
    # warmup is cleared rather than carried over, so it cannot fire blind at
    # the first post-warmup miss (module docstring).
    if state["plateau"] >= 1:
        if warmup_complete:
            new_scale = max(state["lr_scale"] * 0.5, cfg.lr_min_scale)
            if new_scale < state["lr_scale"]:
                logger.info("[LR] lr_scale %.3f -> %.3f", state["lr_scale"], new_scale)
            state["lr_scale"] = new_scale
        else:
            logger.info(
                "[LR] decay held: warmup incomplete, lr_scale stays %.3f",
                state["lr_scale"],
            )
        state["plateau"] = 0

    # decay label smoothing only after 2 consecutive misses AND while the
    # validation loss is still improving: the probe going flat is not by
    # itself evidence that smoothing is what is flattening it
    if (
        state["no_improve"] >= 2
        and loss_record
        and state["label_smoothing"] > cfg.ls_floor
    ):
        new_ls = max(state["label_smoothing"] * 0.5, cfg.ls_floor)
        logger.info("[LS] label_smoothing %.3f -> %.3f", state["label_smoothing"], new_ls)
        state["label_smoothing"] = new_ls
        state["no_improve"] = 0

    if val_loss is not None:
        state["best_val_loss"] = min(state["best_val_loss"], val_loss)

    return improved


def advance_epochs(state: Dict[str, Any], n: int = 1) -> Dict[str, Any]:
    """Count an epoch that produced no new best probe BLEU (called every epoch).

    Kept separate from update_bleu_state because the two run on different
    clocks: this one ticks on epochs, the probe fires every bleu_interval of
    them.
    """
    state["epochs_since_best"] += n
    return state


def should_stop(state: Dict[str, Any], cfg) -> bool:
    return state["epochs_since_best"] >= cfg.patience_epochs


def broadcast_bleu_state(state: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Sync controller state from rank 0 to all ranks (single collective).

    No-op copy when no process group is initialized (single-process
    runs).
    """
    if not (dist.is_available() and dist.is_initialized()):
        return dict(state)

    tensor = torch.tensor([state[k] for k in STATE_KEYS], dtype=torch.float32, device=device)
    dist.broadcast(tensor, src=0)
    return dict(zip(STATE_KEYS, tensor.tolist()))
