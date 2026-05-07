#!/usr/bin/env -S uv run
"""Entry point for LM-style fine-tuning.

Usage
-----
Basic run with a config file:
    python train.py configs/sst2_lm.toml

Override any config key from the command line (dotted path):
    python train.py configs/sst2_lm.toml --optimizer.type=mezo
    python train.py configs/sst2_lm.toml --model.name=facebook/opt-1.3b --data.num_train=64

Boolean flags use the --key / --no-key convention:
    python train.py configs/sst2_lm.toml --use_wandb
    python train.py configs/sst2_lm.toml --no-optimizer.multiple_sample

Run without a config file (uses dataclass defaults):
    python train.py --model.name=facebook/opt-125m --optimizer.type=adamw
"""

import ast
import argparse
import dataclasses
import logging
import sys

try:
    import tomllib  # Python 3.11+ stdlib
except ImportError:
    try:
        import tomli as tomllib  # pip install tomli
    except ImportError:
        sys.exit(
            "tomllib not found. Either use Python ≥3.11 or: pip install tomli"
        )

from finetuning import DataConfig, FinetuneConfig, ModelConfig, OptimizerConfig, run


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
# Show DEBUG-level messages from the training loop
logging.getLogger("finetuning").setLevel(logging.DEBUG)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _parse_value(s: str):
    """Parse a CLI string into a typed Python value."""
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() in ("none", "null"):
        return None
    try:
        return ast.literal_eval(s)
    except (SyntaxError, ValueError):
        return s


def _nested_set(d: dict, dotted_key: str, value) -> None:
    """Set a value in a nested dict using a dotted key.

    Example: _nested_set(d, "optimizer.type", "mezo") →
        d["optimizer"]["type"] = "mezo"
    """
    parts = dotted_key.split(".")
    node = d
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _load_toml(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _pick_fields(src: dict, cls) -> dict:
    """Return only the keys from *src* that are valid fields of *cls*."""
    valid = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in src.items() if k in valid}


def structure_config(d: dict) -> FinetuneConfig:
    """Map a (possibly nested) dict to a :class:`FinetuneConfig`.

    Unknown keys are silently ignored so TOML comments / extra fields
    don't cause errors.
    """
    model     = ModelConfig(**_pick_fields(d.get("model", {}), ModelConfig))
    data      = DataConfig(**_pick_fields(d.get("data", {}), DataConfig))
    optimizer = OptimizerConfig(**_pick_fields(d.get("optimizer", {}), OptimizerConfig))

    top_level = {
        k: v for k, v in d.items()
        if k not in ("model", "data", "optimizer")
    }
    return FinetuneConfig(
        model=model,
        data=data,
        optimizer=optimizer,
        **_pick_fields(top_level, FinetuneConfig),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune an LLM with MeZO / AdamW / LowDim / AGZO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Path to a TOML config file (optional — dataclass defaults are used otherwise).",
    )
    args, extras = parser.parse_known_args()

    cfg_dict: dict = {}
    if args.config:
        cfg_dict = _load_toml(args.config)

    # Apply CLI overrides
    for opt in extras:
        if not opt.startswith("--"):
            parser.error(
                f"Unexpected positional argument: {opt!r}\n"
                "CLI overrides must start with '--', e.g. --optimizer.type=mezo"
            )
        opt = opt.lstrip("--")
        if "=" in opt:
            key, val = opt.split("=", 1)
            _nested_set(cfg_dict, key, _parse_value(val))
        elif opt.startswith("no-"):
            _nested_set(cfg_dict, opt[3:], False)
        else:
            _nested_set(cfg_dict, opt, True)

    config = structure_config(cfg_dict)
    run(config, config_path=args.config)


if __name__ == "__main__":
    main()
