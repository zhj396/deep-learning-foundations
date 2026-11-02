"""Training configuration: dataclass + CLI + JSON/YAML persistence.

Every tunable is a real dataclass field. The CLI is generated from the
fields, so adding a knob in one place exposes it everywhere.
"""

import argparse
import json
import sys
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, get_args, get_origin

import yaml


# Splits the BLEU control probe may read (Config.bleu_split).
SPLITS = ("valid", "test")


# -------------------------
# Runtime environment
# -------------------------
class ProjectEnv:
    """Detect the execution environment and return a writable root dir."""

    def __init__(self) -> None:
        self.root_dir: Path = self._detect_root_dir()

    @staticmethod
    def _detect_root_dir() -> Path:
        # Google Colab
        if "google.colab" in sys.modules:
            return Path("/content")
        # Kaggle notebook: /kaggle/working is the writable output dir
        if Path("/kaggle/working").exists():
            return Path("/kaggle/working")
        # Plain script / Jupyter: current working directory
        return Path.cwd()


# -------------------------
# Configuration
# -------------------------
@dataclass
class Config:
    # ---- special-token ids (must match the SentencePiece model) ----
    pad_idx: int = 0
    unk_idx: int = 1
    bos_idx: int = 2
    eos_idx: int = 3

    # ---- data ----
    seed: int = 41
    data_vocab: Optional[str] = None  # dir with {train,valid,test}.{en,pt} + spm_en_pt.model
    vocab_size: int = 32_000          # informational; overwritten from the spm model at startup
    max_len: int = 128
    batch_size: int = 32
    num_workers: int = 2

    # ---- model ----
    # The paper's base configuration: 6+6 layers, d_model 512, 8 heads of
    # head_dim 64, d_ff 2048, tied embed<->out -- 76,940,544 parameters on a
    # 32k shared vocab. A narrower stand-in (256 / 4 heads / 1024 + 16k,
    # 19.3M) had been substituted on a one-parameter-per-ten-training-tokens
    # argument; it reached the same test BLEU at a quarter of the parameters
    # with a lower probe (55.09 vs 58.37), so the corpus did not behave the
    # way that argument predicted and the paper's own width is back.
    d_model: int = 512
    num_layers: int = 6
    num_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    tie_weights: bool = True
    weight_decay: float = 1e-5

    # ---- training ----
    epochs: int = 30
    # The paper's 4000. Noam counts optimizer UPDATES, and one update covers
    # batch_size * world_size * accumulation_steps pairs, so the ramp's share
    # of a run depends on the batch: at the Kaggle batch (64 x 2 x 4 = 512
    # pairs, ~516 updates/epoch here) 4000 updates span ~7.8 epochs of a
    # 30-epoch run, where in the paper they were ~4% of the schedule. That
    # is why the controller holds its LR decay until the ramp has finished
    # (see bleu_control) -- halving a ramp that is still climbing caps a
    # peak the schedule has not reached yet.
    warmup_steps: int = 4000
    factor: float = 1.0
    lr_min_scale: float = 0.1
    clip_grad: float = 1.0
    accumulation_steps: int = 4
    use_amp: bool = False
    label_smoothing: float = 0.1
    # Epochs without a new best probe BLEU before stopping. Epochs, not probe
    # evaluations: with patience counted in evaluations the same number means
    # 8 epochs at bleu_interval=1 and 40 at bleu_interval=5, so tuning it
    # together with the probe frequency silently stretches the deadline.
    patience_epochs: int = 10
    bleu_interval: int = 5
    bleu_batches: int = 20      # sentences probed = bleu_batches * batch_size, split over ranks
    # Probe decode cap. None means "use max_len", which is what selection
    # wants: a control signal that decodes shorter than the number being
    # reported is optimising a different metric, and cutting a runaway
    # hypothesis short hides exactly the failure a report later exposes.
    # Set it lower only to make a smoke run cheap, and read the warning.
    bleu_max_len: Optional[int] = None
    # Split the control signal comes from. Selection belongs on validation:
    # the best checkpoint, the label-smoothing/LR decays and early stopping all
    # key off this probe, so scoring it on test would report a chosen-maximum
    # rather than a generalization estimate. "test" is offered for deliberate
    # diagnostics of that bias, not as a default.
    bleu_split: str = "valid"
    # Smallest BLEU gain treated as progress. The probe is a fixed sentence set
    # re-scored every time, so consecutive evaluations are paired and the
    # sampling noise is small: on a converged run seven consecutive probes
    # reproduced to four significant digits. A floor just above zero is enough
    # to stop an unchanged model from counting as progress.
    bleu_min_delta: float = 0.1
    # Floor for the controller's label-smoothing decay. 0.1 is the paper's
    # value; halving it twice already costs most of the regularisation, so
    # below here the decay is a change of objective rather than a tune-up.
    ls_floor: float = 0.05
    final_test: bool = True     # decode the whole test split once, after training
    print_samples: int = 5
    use_beam: bool = False
    beam_size: int = 4
    length_penalty: float = 0.6

    # ---- resume / distributed ----
    resume: bool = False
    resume_ckpt: Optional[str] = None
    no_cuda: bool = False
    timeout: int = 1800                # collective timeout (s); > one rank's BLEU probe
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    find_unused_parameters: bool = False
    trust_checkpoint: bool = False     # opt-in unsafe (full pickle) checkpoint load

    # ---- paths ----
    root_dir: Path = field(default_factory=lambda: ProjectEnv().root_dir)
    ckpt_dir: Path = field(init=False)

    # set when loaded from a file; not a CLI option
    config_file: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)
        self.ckpt_dir = self.root_dir / "checkpoints"
        if self.bleu_split not in SPLITS:
            raise ValueError(
                f"bleu_split must be one of {SPLITS}, got {self.bleu_split!r}"
            )
        if self.patience_epochs < 1:
            raise ValueError(f"patience_epochs must be >= 1, got {self.patience_epochs}")
        if self.bleu_max_len is None:
            # set to the decode length the final test pass will use, so the
            # selection signal measures the reported metric. Kept explicit
            # here (rather than as a min() at the call site) so the resolved
            # config is what gets printed, saved and compared on resume.
            self.bleu_max_len = self.max_len
        elif self.bleu_max_len < 1:
            raise ValueError(f"bleu_max_len must be >= 1, got {self.bleu_max_len}")
        if not 0.0 <= self.ls_floor <= self.label_smoothing:
            raise ValueError(
                f"ls_floor must lie in [0, label_smoothing={self.label_smoothing}], "
                f"got {self.ls_floor}"
            )

    @property
    def probe_decode_len(self) -> int:
        """Decode length the BLEU probe actually uses, and the report's."""
        return min(self.bleu_max_len, self.max_len)

    # -------------------------
    # Serialization
    # -------------------------
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4)

    def save_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f)

    @staticmethod
    def load(path: str) -> "Config":
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f) if path.suffix == ".json" else yaml.safe_load(f)

        # ckpt_dir is derived in __post_init__ and not an __init__ arg
        data.pop("ckpt_dir", None)
        if data.get("root_dir") is not None:
            data["root_dir"] = Path(data["root_dir"])

        cfg = Config(**data)
        cfg.config_file = str(path)
        return cfg

    @classmethod
    def get_field_default(cls, field_name: str) -> Any:
        """Default value of a field (resolving default_factory)."""
        f = cls.__dataclass_fields__.get(field_name)
        if f is None:
            return None
        if f.default is not MISSING:
            return f.default
        if f.default_factory is not MISSING:  # type: ignore[misc]
            return f.default_factory()  # type: ignore[misc]
        return None

    # -------------------------
    # CLI
    # -------------------------
    @staticmethod
    def from_argparse(argv=None) -> "Config":
        parser = argparse.ArgumentParser(
            description="Train a pt->en Transformer (Attention Is All You Need)."
        )

        skip = {"config_file", "ckpt_dir"}
        for f in fields(Config):
            if f.name in skip:
                continue

            default = Config.get_field_default(f.name)

            # Resolve Optional[X] / Union annotations to X for argparse
            t = f.type
            if get_origin(t) is not None:
                concrete = [a for a in get_args(t) if a is not type(None)]
                t = concrete[0] if concrete else str

            if t == bool:
                # BooleanOptionalAction: --flag / --no-flag (Python >= 3.9)
                parser.add_argument(
                    f"--{f.name}", action=argparse.BooleanOptionalAction, default=default
                )
            elif t == Path:
                parser.add_argument(f"--{f.name}", type=Path, default=default)
            else:
                parser.add_argument(f"--{f.name}", type=t, default=default)

        parser.add_argument(
            "--resume-cfg", type=str, default=None,
            help="path to a saved config.json/yaml to resume settings from",
        )

        args = parser.parse_args(argv)

        if args.resume_cfg is not None:
            cfg = Config.load(args.resume_cfg)
            print(f"[Config] Resumed from {args.resume_cfg}")
        else:
            cfg = Config()

        # CLI values override the (possibly loaded) config only when they
        # differ from the dataclass default. Limitation: a True value from a
        # resumed config cannot be flipped off via a plain --flag (pass
        # --no-<flag>, which sets False != default only for True defaults).
        for k, v in vars(args).items():
            if k == "resume_cfg" or not hasattr(cfg, k):
                continue
            if v != Config.get_field_default(k):
                setattr(cfg, k, v)
                print(f"[Config] Override {k} = {v}")

        return cfg
