"""BLEU-driven controller logic without a process group."""

from types import SimpleNamespace

import torch

from bleu_control import (
    STATE_KEYS,
    advance_epochs,
    broadcast_bleu_state,
    default_bleu_state,
    should_stop,
    update_bleu_state,
)


def _cfg(patience_epochs=3, ls_floor=0.05):
    return SimpleNamespace(label_smoothing=0.1, lr_min_scale=0.1,
                           patience_epochs=patience_epochs, ls_floor=ls_floor,
                           bleu_min_delta=0.1)


def test_improvement_resets_counters():
    cfg = _cfg()
    state = default_bleu_state(cfg)
    assert update_bleu_state(state, 5.0, cfg, val_loss=6.0)  # first score always improves
    assert state["best"] == 5.0
    assert state["best_val_loss"] == 6.0

    advance_epochs(state)
    update_bleu_state(state, 4.0, cfg, val_loss=6.0)  # miss
    assert state["epochs_since_best"] == 1

    assert update_bleu_state(state, 6.0, cfg, val_loss=6.0)  # improvement
    assert state["epochs_since_best"] == 0
    assert state["no_improve"] == 0
    assert state["plateau"] == 0
    assert state["best"] == 6.0


def test_lr_scale_halves_with_floor():
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg, val_loss=6.0)
    for _ in range(6):  # 1.0 -> 0.5 -> 0.25 -> 0.125 -> floor 0.1
        update_bleu_state(state, 1.0, cfg, val_loss=6.0)
    assert abs(state["lr_scale"] - cfg.lr_min_scale) < 1e-9


def test_gain_below_the_noise_floor_counts_as_a_miss():
    """bleu_min_delta stops sampling noise from resetting the plateau counters."""
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 20.0, cfg, val_loss=6.0)

    assert update_bleu_state(state, 20.05, cfg, val_loss=5.0) is False
    assert state["best"] == 20.0, "a miss must not record the noisy score as best"
    assert state["epochs_since_best"] == 0, "no epoch ticked in this simulation"

    assert update_bleu_state(state, 20.0 + 3 * cfg.bleu_min_delta, cfg, val_loss=5.0)
    assert state["epochs_since_best"] == 0
    assert abs(state["best"] - (20.0 + 3 * cfg.bleu_min_delta)) < 1e-9


# -------------------------
# Patience counts epochs, not probe evaluations
# -------------------------
def _run(bleu_interval, epochs, bleu, val_loss, cfg):
    """Return the epoch the controller stops at, given a plateau from epoch 1."""
    state = default_bleu_state(cfg)
    update_bleu_state(state, 50.0, cfg, val_loss=1.0)  # the best, then nothing changes
    for epoch in range(1, epochs + 1):
        advance_epochs(state)
        if epoch % bleu_interval == 0:
            update_bleu_state(state, bleu, cfg, val_loss=val_loss)
        if should_stop(state, cfg):
            return epoch
    return None


def test_patience_counts_epochs_not_probe_evaluations():
    """The same run must end on the same epoch whatever bleu_interval is."""
    cfg = _cfg(patience_epochs=6)
    stops = [_run(i, 40, bleu=50.0, val_loss=1.0, cfg=cfg) for i in (1, 2, 3, 5)]
    assert stops == [6, 6, 6, 6], f"stop epoch depends on the probe interval: {stops}"


def test_patience_is_not_inflated_by_probe_frequency():
    """Counting patience in evaluations made it interval-scaled -- 8 misses at
    bleu_interval=2 held off the stop for 16 epochs."""
    cfg = _cfg(patience_epochs=6)
    every_epoch = _run(1, 40, bleu=50.0, val_loss=1.0, cfg=cfg)
    every_second = _run(2, 40, bleu=50.0, val_loss=1.0, cfg=cfg)
    assert every_epoch == every_second == cfg.patience_epochs


def test_should_stop_at_patience():
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg, val_loss=6.0)
    for i in range(cfg.patience_epochs):
        advance_epochs(state)
        if i < cfg.patience_epochs - 1:
            assert not should_stop(state, cfg)
    assert should_stop(state, cfg)


# -------------------------
# Label smoothing decays on evidence, not on a timer
# -------------------------
def test_label_smoothing_halves_after_two_misses_with_loss_progress():
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg, val_loss=6.0)

    update_bleu_state(state, 4.0, cfg, val_loss=5.0)  # miss 1
    assert state["label_smoothing"] == 0.1

    update_bleu_state(state, 4.0, cfg, val_loss=4.0)  # miss 2, loss still falling
    assert abs(state["label_smoothing"] - 0.05) < 1e-9
    assert state["no_improve"] == 0  # counter reset after decay


def test_label_smoothing_untouched_when_the_loss_has_stalled_too():
    """A flat probe with a flat loss says the metric stopped responding, not
    that regularisation is what is holding it back."""
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg, val_loss=6.0)
    for _ in range(6):
        update_bleu_state(state, 4.0, cfg, val_loss=6.0)  # misses, loss never improves
        assert state["label_smoothing"] == 0.1
    assert state["lr_scale"] == cfg.lr_min_scale, "the LR lever must still move"


def test_label_smoothing_decay_stops_at_the_floor():
    cfg = _cfg()
    state = default_bleu_state(cfg)
    for i, loss in enumerate([6.0, 5.0, 4.0, 3.0, 2.0, 1.0]):  # misses + new records
        update_bleu_state(state, 5.0 if i == 0 else 4.0, cfg, val_loss=loss)
    assert abs(state["label_smoothing"] - cfg.ls_floor) < 1e-9, (
        "the decay must not walk past ls_floor towards an unregularised model"
    )


def test_label_smoothing_decay_is_disabled_without_a_loss():
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg)
    update_bleu_state(state, 4.0, cfg)
    update_bleu_state(state, 4.0, cfg)
    assert state["label_smoothing"] == 0.1


# -------------------------
# The LR decay waits for the Noam ramp
# -------------------------
def test_misses_during_warmup_do_not_decay_the_lr_scale():
    """Scaling a ramp that is still climbing caps the peak the schedule has
    not reached yet, instead of cutting a plateau it has one."""
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg, val_loss=6.0)
    for _ in range(6):
        update_bleu_state(state, 1.0, cfg, val_loss=6.0, warmup_complete=False)
    assert state["lr_scale"] == 1.0, "the ramp must be left alone until it peaks"
    assert state["plateau"] == 0, "a warmup miss must be dropped, not banked"


def test_the_first_post_warmup_miss_decays_once():
    """Holding the decay is not a grace period: the first miss after the ramp
    halves exactly as it always did."""
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg, val_loss=6.0)
    update_bleu_state(state, 1.0, cfg, val_loss=6.0, warmup_complete=False)
    update_bleu_state(state, 1.0, cfg, val_loss=6.0, warmup_complete=True)
    assert abs(state["lr_scale"] - 0.5) < 1e-9


def test_warmup_misses_still_tick_patience_and_label_smoothing():
    """Only the LR lever waits for the ramp. Patience and the LS evidence
    chain keep running during warmup, or a stalled model would train for
    another 7 epochs untimed."""
    cfg = _cfg()
    state = default_bleu_state(cfg)
    update_bleu_state(state, 5.0, cfg, val_loss=1.0)
    for i in range(cfg.patience_epochs):
        advance_epochs(state)
        update_bleu_state(state, 4.0, cfg, val_loss=0.9 - 0.1 * i,
                          warmup_complete=False)
    assert state["lr_scale"] == 1.0
    assert abs(state["label_smoothing"] - cfg.ls_floor) < 1e-9
    assert should_stop(state, cfg)


# -------------------------
# State plumbing
# -------------------------
def test_state_keys_are_collective_safe():
    """broadcast_bleu_state packs the state into one float tensor: a key that
    is missing, or holds a non-number, breaks the run mid-training."""
    cfg = _cfg()
    state = default_bleu_state(cfg)
    assert set(STATE_KEYS) == set(state)
    torch.tensor([state[k] for k in STATE_KEYS], dtype=torch.float32)  # must not raise


def test_broadcast_is_noop_without_process_group():
    cfg = _cfg()
    state = default_bleu_state(cfg)
    out = broadcast_bleu_state(state, torch.device("cpu"))
    assert out == state
    assert out is not state  # returns a copy
