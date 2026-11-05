"""Config invariants for the probe/report knobs (config.py has no other suite).

Everything here is checked on the dataclass itself: the CLI is generated
from its fields, so one test of the fields and one of the generated flags
covers both surfaces.
"""

import pytest

from config import Config


def test_probe_defaults_keep_selection_off_test():
    cfg = Config()
    assert cfg.bleu_split == "valid", "selection must not read the reported split"
    assert cfg.final_test is True, "the reported number needs one full-split pass"
    assert cfg.bleu_min_delta > 0.0, "a strict > would let BLEU noise defer plateaus"
    assert cfg.probe_decode_len == cfg.max_len, (
        "a probe that decodes shorter than the report optimises another metric"
    )


def test_patience_is_counted_in_epochs():
    cfg = Config()
    assert cfg.patience_epochs >= cfg.bleu_interval, (
        "patience shorter than one probe interval stops before the second probe"
    )
    assert cfg.ls_floor < cfg.label_smoothing, "the decay must have somewhere to go"


def test_probe_decode_length_can_be_capped_below_the_model_limit():
    assert Config(bleu_max_len=32).probe_decode_len == 32
    # above max_len there is nothing left to decode; the cap is what runs
    assert Config(bleu_max_len=10_000).probe_decode_len == Config().max_len


def test_controller_knobs_are_validated_at_construction():
    for kwargs in (
        {"patience_epochs": 0},
        {"bleu_max_len": 0},
        {"ls_floor": 0.5},    # above label_smoothing: the decay could never run
        {"ls_floor": -0.1},
    ):
        with pytest.raises(ValueError, match=list(kwargs)[0]):
            Config(**kwargs)


def test_unknown_split_is_rejected_at_construction():
    with pytest.raises(ValueError, match="bleu_split"):
        Config(bleu_split="train")


def test_both_supported_splits_construct():
    for split in ("valid", "test"):
        assert Config(bleu_split=split).bleu_split == split


def test_json_roundtrip_keeps_the_probe_knobs(tmp_path):
    cfg = Config(bleu_split="test", bleu_min_delta=0.25, final_test=False)
    path = tmp_path / "config.json"
    cfg.save_json(str(path))

    back = Config.load(str(path))
    assert back.bleu_split == "test"
    assert back.bleu_min_delta == 0.25
    assert back.final_test is False


def test_cli_exposes_the_probe_knobs():
    cfg = Config.from_argparse(["--bleu_split", "test", "--no-final_test"])
    assert cfg.bleu_split == "test"
    assert cfg.final_test is False
