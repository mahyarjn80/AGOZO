# finetunellm-standalone

A self-contained directory for LM-style few-shot fine-tuning of OPT models on classification benchmarks. Supports **AdamW**, **MeZO** (memory-efficient zeroth-order), **LowDim**, **LOZO**, and **AGZO** optimizers with full, LoRA, or prefix PEFT modes.

---

## Directory structure

```
standalone/
├── configs/
│   └── sst2_lm.toml       # example config (edit to change model/task/optimizer)
├── finetune/
│   ├── __init__.py
│   └── utils/
│       ├── __init__.py
│       ├── lora.py         # LoRA injection for OPT / LLaMA / Gemma
│       └── prefix.py       # Prefix tuning injection for OPT
├── finetuning.py           # core training loop, optimizers, and data loaders
├── train.py                # CLI entry point
├── pyproject.toml          # project metadata + dependencies (uv / pip)
└── README.md
```

---

## Supported tasks

| Key      | Dataset              | Labels |
|----------|----------------------|--------|
| `sst2`   | GLUE SST-2           | negative / positive |
| `rte`    | SuperGLUE RTE        | entailment / not entailment |
| `cb`     | SuperGLUE CB         | entailment / contradiction / neutral |
| `boolq`  | BoolQ                | no / yes |
| `wic`    | SuperGLUE WiC        | different sense / same sense |

---

## Quick start

### 1. Install uv

If you don't have uv yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Run training

No separate install step needed — `uv run` creates an isolated virtualenv and
installs all dependencies automatically on the first run:

```bash
cd standalone
uv run train.py configs/sst2_lm.toml
```

uv resolves the `pyproject.toml` in the current directory, pins a fresh
environment, and runs the script inside it — completely isolated from any
system Python, conda, or miniforge installation.

Results are saved to `results/<model>/<task>/<run_name>/`:
- `summary.json`     — best dev accuracy, final loss, wall-clock time, VRAM usage
- `train_loss.json`  — per-step training loss
- `eval_results.json`— per-evaluation-checkpoint dev accuracy
- `config.toml`      — a copy of the config used for the run

---

## Configuration

All options live in a TOML file. Copy `configs/sst2_lm.toml` and adjust as needed.

```toml
max_steps = 8000      # total training steps
eval_steps = 50       # evaluate every N steps
seed = 42

[model]
name  = "facebook/opt-125m"   # any HuggingFace OPT model
peft  = "full"                # "full" | "lora" | "prefix"
dtype = "float16"             # "float32" | "float16" | "bfloat16"
lora_r     = 8                # LoRA rank  (peft="lora" only)
lora_alpha = 16               # LoRA alpha (peft="lora" only)
num_prefix = 10               # prefix length (peft="prefix" only)

[data]
task      = "sst2"   # see supported tasks above
num_train = 64       # training examples (subsampled from HF dataset)
num_dev   = 32       # dev examples
max_length = 512     # max sequence length in tokens
batch_size = 16
seed = 42

[optimizer]
type         = "mezo"    # "adamw" | "mezo" | "lowdim" | "lozo" | "agzo"
lr           = 1e-7
weight_decay = 0.0
zo_eps       = 1e-3      # ZO finite-difference epsilon (ignored for adamw)

# --- LowDim / LOZO / AGZO only ---
rank_r          = 64     # projection subspace rank
step_interval   = 100    # steps between basis resamples
multiple_sample = true   # true → one-sided N-sample; false → antithetic ±ε
num_samples     = 4      # samples per step (when multiple_sample=true)
zo_optimizer    = "muon" # update rule: "sgd" | "muon" | "muon_svd"

# --- AGZO only ---
agzo_power_iter_steps    = 20   # block power-iteration steps for activation subspace
agzo_activation_rank     = 16  # basis rank for activation-guided (targeted) layers
agzo_haar_rank           = 8   # basis rank for Haar-random (non-targeted) layers
agzo_activation_interval = 10  # steps between activation basis refreshes
agzo_haar_interval       = 100 # steps between Haar basis resamples
agzo_debug               = false

# --- Alignment diagnostics (requires use_wandb=true) ---
agzo_alignment_log      = false
agzo_alignment_interval = 20
```

### CLI overrides

Any config key can be overridden from the command line using dotted paths:

```bash
# Change model size
uv run train.py configs/sst2_lm.toml --model.name=facebook/opt-1.3b

# Switch to AdamW + LoRA
uv run train.py configs/sst2_lm.toml \
    --optimizer.type=adamw \
    --optimizer.lr=1e-4 \
    --model.peft=lora \
    --model.lora_r=16

# Run AGZO on RTE with 128 training examples
uv run train.py configs/sst2_lm.toml \
    --data.task=rte \
    --data.num_train=128 \
    --optimizer.type=agzo \
    --optimizer.agzo_activation_rank=32

# Enable wandb logging
uv run train.py configs/sst2_lm.toml --use_wandb

# Boolean flags: --flag (true) / --no-flag (false)
uv run train.py configs/sst2_lm.toml --no-optimizer.multiple_sample
```

### Run without a config file

All config keys default to their dataclass defaults. Provide only what you want to change:

```bash
uv run train.py \
    --model.name=facebook/opt-125m \
    --data.task=sst2 \
    --optimizer.type=mezo \
    --optimizer.lr=1e-5 \
    --max_steps=2000
```

---

## Optimizer quick reference

| `optimizer.type` | Description | Key hyperparameters |
|-----------------|-------------|---------------------|
| `adamw`  | Standard AdamW with backprop | `lr`, `weight_decay` |
| `mezo`   | Memory-Efficient ZO (in-place, no activations stored) | `lr`, `zo_eps` |
| `lowdim` | ZO in a random low-dim subspace | `rank_r`, `step_interval`, `zo_optimizer` |
| `lozo`   | Layer-wise ZO with random subspace | `rank_r`, `step_interval` |
| `agzo`   | Activation-Guided ZO (targeted subspace per layer) | all of the above + `agzo_*` |

---

## Hardware notes

- **GPU**: any CUDA GPU. Use `dtype = "bfloat16"` on A100/H100 for best stability; `"float16"` is fine on V100/A10/A40.
- **MPS (Apple Silicon)**: `dtype = "float32"` recommended (MPS has limited float16 support).
- **CPU**: works but will be slow. Set `dtype = "float32"`.

The device is selected automatically: CUDA → MPS → CPU.

---

## Reproducibility

Set `seed` at both the top level (controls `torch.manual_seed`) and under `[data]` (controls dataset subsampling). Using the same values guarantees identical train/dev splits and weight initialization across runs.

---

## Wandb integration

Set `use_wandb = true` in the config (or `--use_wandb` on the CLI) to log training loss and dev accuracy to [Weights & Biases](https://wandb.ai). Make sure you have run `wandb login` beforehand.

AGZO alignment diagnostics (`agzo_alignment_log = true`) also require wandb.
