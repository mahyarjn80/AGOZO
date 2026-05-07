"""
LM-style fine-tuning of OPT on SST-2 with MeZO.

Three PEFT modes (ModelConfig.peft):
  "full"   – all parameters are trained
  "lora"   – only LoRA A/B matrices          (ZO-Muon lora.py)
  "prefix" – only prefix key/value tensors   (ZO-Muon prefix.py)

Two optimizers (OptimizerConfig.type):
  "adamw"  – standard AdamW with backpropagation
  "mezo"   – memory-efficient zeroth-order, no backprop

The model is trained to predict the verbalized label token following the
SST-2 prompt:  "<sentence> It was terrible/great"
Loss is computed only on the label token(s); the context is masked to -100.

Supported model: facebook/opt-* (OPT family).
LoRA and prefix tuning code are imported directly from ZO-Muon-main/llm/.
"""

import dataclasses
import json
import logging
import math
import re
import time
import typing as tp
import functools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

TIME_BUDGET = 300000   # seconds of wall-clock training time (excluding warmup steps)
WARMUP_STEPS = 5    # steps excluded from time tracking (compilation / first-batch overhead)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelConfig:
    name: str = "facebook/opt-125m"
    peft: tp.Literal["full", "lora", "prefix"] = "lora"
    # float32 is safest; bfloat16 is recommended on A100+ (same range as float32,
    # half the memory); float16 is ZO-Muon's default but can overflow during MeZO
    dtype: tp.Literal["float32", "float16", "bfloat16"] = "float32"
    # LoRA hyperparameters (ignored when peft != "lora")
    lora_r: int = 8
    lora_alpha: int = 16
    # Prefix hyperparameters (ignored when peft != "prefix")
    num_prefix: int = 10


@dataclass(frozen=True)
class DataConfig:
    task: str = "sst2"  # "sst2" | "rte" | "cb" | "boolq" | "wic"
    num_train: int = 1000
    num_dev: int = 1000
    max_length: int = 512   # tokens; sequences are left-truncated to this
    batch_size: int = 16
    seed: int = 42


@dataclass(frozen=True)
class OptimizerConfig:
    type: tp.Literal["adamw", "mezo", "lowdim", "lozo", "agzo"] = "mezo"
    lr: float = 1e-5
    weight_decay: float = 0.0
    zo_eps: float = 1e-3            # MeZO, LowDim, and AGZO
    # ── LowDim hyperparameters ───────────────────────────────────────────────
    rank_r: int = 2                 # subspace rank (r ≪ m)
    step_interval: int = 100        # steps between basis resamples
    multiple_sample: bool = False   # True → one-sided N-sample; False → antithetic ±
    num_samples: int = 4            # samples used when multiple_sample=True
    antithetic_multi: bool = False  # True → antithetic ±ε per sample (requires multiple_sample=True)
    zo_optimizer: tp.Literal["sgd", "muon", "muon_svd"] = "muon"  # update rule
    # ── AGZO-only hyperparameters ─────────────────────────────────────────────
    agzo_power_iter_steps: int = 5       # steps for block power iteration
    agzo_activation_rank: int = 4        # rank for activation-guided (targeted) layers
    agzo_haar_rank: int = 2              # rank for Haar-random (non-targeted) layers
    agzo_activation_interval: int = 100  # steps between activation basis refreshes
    agzo_haar_interval: int = 100        # steps between Haar basis resamples
    agzo_lozo_nontargeted: bool = False  # use raw-Gaussian basis (LOZO-style) instead of Haar for non-targeted params
    agzo_debug: bool = False             # enable per-step debug/warning logs
    # ── Alignment diagnostics (wandb) ─────────────────────────────────────────
    agzo_alignment_log: bool = False     # log ||G@A||^2/||G||^2 ratio to wandb
    agzo_alignment_interval: int = 20   # steps between alignment metric logs


@dataclass(frozen=True)
class FinetuneConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    max_steps: int = 20_000
    eval_steps: int = 1000
    seed: int = 42
    use_wandb: bool = False  # enable wandb logging for train loss + eval accuracy


# ─────────────────────────────────────────────────────────────────────────────
# Generic data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Sample:
    id: int
    data: dict   # raw HF row fields (e.g. {"sentence": ...} for SST-2)
    label: int   # integer class index; indexes into TaskSpec.candidates


@dataclass
class TaskSpec:
    """Pure description of one classification task.

    candidates : ordered list of integer label indices (e.g. [0, 1] or [0, 1, 2])
    verbalizer : maps each candidate integer → the answer word appended to the prompt
    encode     : (Sample) -> str  — prompt WITHOUT the answer (used at eval time)
    verbalize  : (Sample, candidate: int) -> str  — prompt WITH the answer (training loss)
    """
    name: str
    candidates: list[int]
    verbalizer: dict[int, str]
    encode: tp.Callable
    verbalize: tp.Callable


@dataclass
class CandidateBatch:
    """Pre-tokenized, left-padded batch for one candidate answer word.

    Built once from the full dev set; reused across all evaluation calls
    so we never re-tokenize the same samples.
    """
    input_ids: torch.Tensor   # (N, max_len) long, on device
    option_len: int           # tokens that belong to the answer word (same for every row)


# ─────────────────────────────────────────────────────────────────────────────
# Task definitions — SST-2, RTE, CB, BoolQ, WiC
# ─────────────────────────────────────────────────────────────────────────────

def _sst2_encode(s: Sample) -> str:
    return f"{s.data['sentence'].strip()} It was"

SST2_TASK = TaskSpec(
    name="sst2",
    candidates=[0, 1],
    verbalizer={0: "terrible", 1: "great"},
    encode=_sst2_encode,
    verbalize=lambda s, c: f"{s.data['sentence'].strip()} It was {_SST2_VB[c]}",
)
_SST2_VB = SST2_TASK.verbalizer


def _rte_encode(s: Sample) -> str:
    return f"{s.data['premise']}\nDoes this mean that \"{s.data['hypothesis']}\" is true? Yes or No?\n"

RTE_TASK = TaskSpec(
    name="rte",
    candidates=[0, 1],
    verbalizer={0: "Yes", 1: "No"},
    encode=_rte_encode,
    verbalize=lambda s, c: _rte_encode(s) + {0: "Yes", 1: "No"}[c],
)


def _cb_encode(s: Sample) -> str:
    return f"Suppose {s.data['premise']} Can we infer that \"{s.data['hypothesis']}\"? Yes, No, or Maybe?\n"

CB_TASK = TaskSpec(
    name="cb",
    candidates=[0, 1, 2],
    verbalizer={0: "Yes", 1: "No", 2: "Maybe"},
    encode=_cb_encode,
    verbalize=lambda s, c: _cb_encode(s) + {0: "Yes", 1: "No", 2: "Maybe"}[c],
)


def _boolq_encode(s: Sample) -> str:
    q = s.data["question"]
    if not q.endswith("?"):
        q += "?"
    q = q[0].upper() + q[1:]
    return f"{s.data['passage']} {q}\n"

BOOLQ_TASK = TaskSpec(
    name="boolq",
    candidates=[0, 1],
    verbalizer={0: "No", 1: "Yes"},
    encode=_boolq_encode,
    verbalize=lambda s, c: _boolq_encode(s) + {0: "No", 1: "Yes"}[c],
)


def _wic_encode(s: Sample) -> str:
    return (
        f"Does the word \"{s.data['word']}\" have the same meaning "
        f"in these two sentences? Yes, No?\n"
        f"{s.data['sentence1']}\n{s.data['sentence2']}\n"
    )

WIC_TASK = TaskSpec(
    name="wic",
    candidates=[0, 1],
    verbalizer={0: "No", 1: "Yes"},
    encode=_wic_encode,
    verbalize=lambda s, c: _wic_encode(s) + {0: "No", 1: "Yes"}[c],
)


# ─────────────────────────────────────────────────────────────────────────────
# Task registry + data loaders
# ─────────────────────────────────────────────────────────────────────────────

def _hf_load_split(hf_name, hf_config, split, num, seed, build_fn) -> list[Sample]:
    from datasets import load_dataset as _hf_load
    d = (_hf_load(hf_name, hf_config) if hf_config else _hf_load(hf_name))[split]
    rng = np.random.RandomState(seed)
    n   = min(num, len(d))
    idx = rng.permutation(len(d))[:n].tolist()
    return [build_fn(d[i], i) for i in idx]


def _load_task_data(task_name: str, split: str, num: int, seed: int) -> list[Sample]:
    """Load and subsample one split of any supported task."""
    name = task_name.lower()
    if name == "sst2":
        hf_split = "validation" if split == "validation" else split
        return _hf_load_split(
            "glue", "sst2", hf_split, num, seed,
            lambda r, i: Sample(id=int(r["idx"]), data={"sentence": r["sentence"]}, label=int(r["label"])),
        )
    if name == "rte":
        return _hf_load_split(
            "super_glue", "rte", split, num, seed,
            lambda r, i: Sample(id=i, data=r, label=int(r["label"])),
        )
    if name == "cb":
        return _hf_load_split(
            "super_glue", "cb", split, num, seed,
            lambda r, i: Sample(id=i, data=r, label=int(r["label"])),
        )
    if name == "boolq":
        return _hf_load_split(
            "boolq", None, split, num, seed,
            lambda r, i: Sample(id=i, data=r, label=int(r["answer"])),
        )
    if name == "wic":
        return _hf_load_split(
            "super_glue", "wic", split, num, seed,
            lambda r, i: Sample(id=i, data=r, label=int(r["label"])),
        )
    raise ValueError(f"Unknown task '{task_name}'. Supported: sst2, rte, cb, boolq, wic")


TASK_REGISTRY: dict[str, TaskSpec] = {
    "sst2":  SST2_TASK,
    "rte":   RTE_TASK,
    "cb":    CB_TASK,
    "boolq": BOOLQ_TASK,
    "wic":   WIC_TASK,
}


# ─────────────────────────────────────────────────────────────────────────────
# Tokenization, batching, DataLoader
# ─────────────────────────────────────────────────────────────────────────────

def precompute_candidate_batches(
    samples: list[Sample],
    task: TaskSpec,
    tokenizer,
    max_length: int,
    device: torch.device,
) -> list[CandidateBatch]:
    """Tokenize and left-pad `samples` for every candidate answer word — done once.

    Returns one CandidateBatch per entry in task.candidates (in order).
    Tensors are moved to `device` immediately so forward passes incur no
    host-to-device copy overhead.
    """
    pad_id  = tokenizer.pad_token_id
    batches: list[CandidateBatch] = []

    for candidate in task.candidates:
        ids_list: list[list[int]] = []
        option_len = 0
        for s in samples:
            full_ids = tokenizer.encode(task.verbalize(s, candidate))
            ctx_ids  = tokenizer.encode(task.encode(s))
            option_len = len(full_ids) - len(ctx_ids)
            full_ids   = full_ids[:1] + full_ids[1:][-(max_length - 1):]
            ids_list.append(full_ids)

        max_len = max(len(ids) for ids in ids_list)
        padded  = torch.full((len(ids_list), max_len), pad_id, dtype=torch.long, device=device)
        for i, ids in enumerate(ids_list):
            padded[i, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long, device=device)

        batches.append(CandidateBatch(input_ids=padded, option_len=option_len))

    return batches


class ClassificationDataset(Dataset):
    """Pre-tokenizes training samples for any classification task.

    Each item is (input_ids, option_len) where option_len is the number of
    trailing tokens belonging to the answer word — the only tokens that
    contribute to the training loss.
    """

    def __init__(self, samples: list[Sample], task: TaskSpec, tokenizer, max_length: int) -> None:
        self._items: list[tuple[list[int], int]] = []
        for s in samples:
            full_ids = tokenizer.encode(task.verbalize(s, s.label))
            ctx_ids  = tokenizer.encode(task.encode(s))
            option_len = len(full_ids) - len(ctx_ids)
            if len(full_ids) > max_length:
                full_ids = full_ids[:1] + full_ids[1:][-(max_length - 1):]
            self._items.append((full_ids, option_len))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self._items[idx]


def _collate(batch: list[tuple[list[int], int]], pad_token_id: int):
    """Left-pad all sequences to the length of the longest in the batch."""
    ids_list, option_lens = zip(*batch)
    max_len = max(len(ids) for ids in ids_list)
    padded  = torch.full((len(ids_list), max_len), pad_token_id, dtype=torch.long)
    for i, ids in enumerate(ids_list):
        padded[i, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long)
    return padded, list(option_lens)


def build_dataloader(
    samples: list[Sample],
    task: TaskSpec,
    tokenizer,
    cfg: DataConfig,
    shuffle: bool,
) -> DataLoader:
    ds      = ClassificationDataset(samples, task, tokenizer, cfg.max_length)
    collate = functools.partial(_collate, pad_token_id=tokenizer.pad_token_id)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, collate_fn=collate)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading and PEFT injection
# ─────────────────────────────────────────────────────────────────────────────

_TORCH_DTYPES = {
    "float32":  torch.float32,
    "float16":  torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_model(cfg: ModelConfig):
    """Load OPT from HuggingFace and inject LoRA or prefix tuning.

    LoRA and PrefixTuning are imported from finetune.utils at call time.
    Both freeze all original parameters and mark only their new tensors as
    requires_grad=True, which MeZO (and AdamW) will then pick up.
    """
    torch_dtype = _TORCH_DTYPES[cfg.dtype]
    is_float16  = cfg.dtype == "float16"   # lora.py / prefix.py need this flag

    model = AutoModelForCausalLM.from_pretrained(cfg.name, torch_dtype=torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(cfg.name, use_fast=False)
    tokenizer.pad_token_id = 1  # OPT uses token 1 as padding
    logger.info("Loaded %s in %s", cfg.name, cfg.dtype)

    if cfg.peft == "lora":
        from finetune.utils.lora import LoRA
        LoRA(model, r=cfg.lora_r, alpha=cfg.lora_alpha, float16=is_float16)
        logger.info("LoRA injected  (r=%d, alpha=%d)", cfg.lora_r, cfg.lora_alpha)

    elif cfg.peft == "prefix":
        from finetune.utils.prefix import PrefixTuning
        PrefixTuning(model, num_prefix=cfg.num_prefix, reparam=False, float16=is_float16)
        logger.info("Prefix tuning injected  (num_prefix=%d)", cfg.num_prefix)

    else:
        logger.info("Full fine-tuning: all parameters trainable")

    # Ensure every parameter (including freshly injected PEFT weights) is in the
    # target dtype.  lora.py/prefix.py only call .half() for float16; for bfloat16
    # the new parameters would otherwise remain float32.
    model.to(torch_dtype)  # type: ignore[arg-type]

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info("Trainable: %d / %d params  (%.2f%%)", trainable, total, 100 * trainable / total)
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Loss and evaluation
# ─────────────────────────────────────────────────────────────────────────────

def lm_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    option_lens: list[int],
    device: torch.device,
    pad_token_id: int,
) -> torch.Tensor:
    """Cross-entropy loss restricted to answer tokens only.

    input_ids   : (B, L) left-padded token IDs
    option_lens : list of B ints — how many trailing tokens are the answer
    """
    shift_labels = input_ids[:, 1:].clone()   # (B, L-1)

    # Mask padding tokens
    shift_labels[shift_labels == pad_token_id] = -100

    # Mask context — keep only the last option_len tokens per row
    for i, opt_len in enumerate(option_lens):
        if opt_len > 0:
            shift_labels[i, :-opt_len] = -100
        else:
            shift_labels[i, :] = -100

    # logits_to_keep=arange(L-1) tells the model to only run lm_head on the first
    # L-1 hidden states, returning a contiguous (B, L-1, V) tensor directly.
    # use_cache=False suppresses KV-cache allocation in eval mode.
    seq_len = input_ids.shape[1]
    keep_idx = torch.arange(seq_len - 1, device=input_ids.device)
    logits = model(input_ids, use_cache=False, logits_to_keep=keep_idx).logits  # (B, L-1, V), contiguous

    return F.cross_entropy(
        logits.float().view(-1, logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


_EVAL_CHUNK = 64   # max batch size per eval forward pass; limits peak attention VRAM

@torch.inference_mode()
def _score_candidate(
    model: torch.nn.Module,
    batch: CandidateBatch,
) -> torch.Tensor:
    """Score all N samples in mini-batches → (N,) mean log-prob tensor.

    Only runs lm_head on the option_len answer positions (not all L positions),
    and chunks the N dev samples into groups of _EVAL_CHUNK to cap the peak
    attention tensor size at each transformer layer.
    """
    N, L = batch.input_ids.shape
    opt = batch.option_len
    keep_idx = torch.arange(L - opt - 1, L - 1, device=batch.input_ids.device)
    chunks = []
    for start in range(0, N, _EVAL_CHUNK):
        chunk_ids = batch.input_ids[start : start + _EVAL_CHUNK]          # (c, L)
        logits    = model(chunk_ids, use_cache=False, logits_to_keep=keep_idx).logits  # (c, opt, V)
        labels    = chunk_ids[:, -opt:]                                    # (c, opt)
        log_probs = F.log_softmax(logits, dim=-1)
        token_lp  = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)  # (c, opt)
        chunks.append(token_lp.mean(dim=-1))                               # (c,)
    return torch.cat(chunks)                                               # (N,)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    candidate_batches: list[CandidateBatch],
    dev_samples: list[Sample],
    device: torch.device,
) -> tuple[float, torch.Tensor]:
    """Evaluate accuracy using pre-computed candidate batches.

    Runs exactly one forward pass per candidate, with all dev samples batched
    together.  No tokenization happens here.

    Returns:
        accuracy   – fraction of correct predictions
        all_scores – (N, C) tensor of mean log-probs, one column per candidate
    """
    model.eval()
    all_scores  = torch.stack([_score_candidate(model, b) for b in candidate_batches], dim=1)
    predictions = all_scores.argmax(dim=1)
    labels      = torch.tensor([s.label for s in dev_samples], device=device)
    accuracy    = (predictions == labels).float().mean().item()
    return accuracy, all_scores


def show_predictions(
    all_scores: torch.Tensor,
    dev_samples: list[Sample],
    task: TaskSpec,
    n: int = 4,
    rng: np.random.RandomState | None = None,
) -> None:
    """Log n randomly chosen dev samples using already-computed scores.

    Accepts the (N, C) score tensor returned by `evaluate` so no additional
    forward pass is needed.
    """
    if rng is None:
        rng = np.random.RandomState()
    indices     = rng.choice(len(dev_samples), size=min(n, len(dev_samples)), replace=False)
    predictions = all_scores.argmax(dim=1).tolist()

    rows = []
    for i in indices:
        s       = dev_samples[i]
        pred    = predictions[i]
        match   = "✓" if pred == s.label else "✗"
        snippet = task.encode(s).replace("\n", " ")[:60]
        rows.append((snippet, task.verbalizer[s.label], task.verbalizer[pred], match))

    w = min(60, max(len(r[0]) for r in rows))
    header = f"{'prompt (truncated)':<{w}}  {'correct':<9}  {'predicted':<9}"
    logger.info("Sample predictions:\n  %s\n  %s\n  %s",
                header,
                "─" * len(header),
                "\n  ".join(f"{snippet:<{w}}  {correct:<9}  {pred:<9}  {match}"
                            for snippet, correct, pred, match in rows))


# ─────────────────────────────────────────────────────────────────────────────
# Newton-Schulz helpers (used by LowDim Muon update)
# ─────────────────────────────────────────────────────────────────────────────

def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute the orthogonal factor of G via 5-step Newton-Schulz iteration.

    Returns a matrix of the same shape whose columns (or rows) are
    approximately orthonormal — the "sign" matrix of G in the SVD sense.

    For float16 / bfloat16 inputs the computation is done in float32 to avoid:
      • norm-squared overflow (float16 max ~65504 is easily exceeded for large
        matrices with O(r·n) elements)
      • NS non-convergence due to limited mantissa precision in half types

    From ZO-Muon-main/llm/LowDimTrainer.py.
    """
    assert G.ndim >= 2
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    if G.dtype in (torch.float16, torch.bfloat16):
        G = G.float()
    X = G
    # Work with the wide orientation (fewer rows than cols) for efficiency
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    # Normalise so spectral norm ≤ 1 (convergence requirement)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(orig_dtype)


def _zeropower_via_svd(G: torch.Tensor) -> torch.Tensor:
    """Orthogonalize G via full SVD (U @ Vᵀ).

    More numerically stable than Newton-Schulz but more expensive.
    Upcasts to float32 for half-precision inputs.
    """
    assert G.ndim >= 2
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        G = G.mT
    orig_dtype = G.dtype
    if G.dtype in (torch.float16, torch.bfloat16):
        U, _, Vh = torch.linalg.svd(G.float(), full_matrices=False)
        X = (U @ Vh).to(orig_dtype)
    else:
        U, _, Vh = torch.linalg.svd(G, full_matrices=False)
        X = U @ Vh
    if transposed:
        X = X.mT
    return X


def _agzo_power_iteration(activation_2d: torch.Tensor, num_steps: int, rank: int) -> torch.Tensor:
    """Block power iteration to find the top-`rank` right singular vectors of activation_2d.

    Mirrors ActivationGuidedZO trainer._agzo_power_iteration().
    Much cheaper than full SVD: O(steps * tokens * hidden * rank) vs O(tokens * hidden^2).

    activation_2d : [tokens, hidden]
    returns       : [rank, hidden]  — orthonormal row-basis (principal input directions)
    """
    hidden_dim = activation_2d.shape[1]
    num_steps  = max(1, int(num_steps))
    rank       = max(1, min(int(rank), hidden_dim))

    # torch.linalg.qr is not implemented on MPS; run QR steps on CPU.
    dev = activation_2d.device
    use_cpu_qr = dev.type == "mps"

    if use_cpu_qr:
        q = torch.randn(hidden_dim, rank, dtype=activation_2d.dtype)  
        q, _ = torch.linalg.qr(q, mode="reduced")           # [hidden, rank]
        q = q.to(dev)
    else:
        q = torch.randn(hidden_dim, rank, device=dev, dtype=activation_2d.dtype)
        q, _ = torch.linalg.qr(q, mode="reduced")

    for _ in range(num_steps):
        y = activation_2d.matmul(q)                      # [tokens, rank]
        z = activation_2d.transpose(0, 1).matmul(y)      # [hidden, rank]  (= AᵀAq)
        if not torch.isfinite(z).all():
            break
        if use_cpu_qr:
            q, _ = torch.linalg.qr(z.cpu(), mode="reduced")
            q = q.to(dev)
        else:
            q, _ = torch.linalg.qr(z, mode="reduced")

    return q.transpose(0, 1)                             # [rank, hidden]


# ─────────────────────────────────────────────────────────────────────────────
# MeZO optimizer
# ─────────────────────────────────────────────────────────────────────────────

class MeZOOptimizer:
    """Memory-Efficient Zeroth-Order optimizer.

    Estimates the gradient via two forward passes (no backprop):
        projected_grad = (L(θ + ε·z) − L(θ − ε·z)) / (2ε)
        θ ← θ − lr · projected_grad · z

    z is never stored; it is regenerated deterministically from a seed.
    Memory cost is identical to inference — only the model parameters.
    """

    def __init__(self, model: torch.nn.Module, lr: float, zo_eps: float, weight_decay: float) -> None:
        self.model        = model
        self.lr           = lr
        self.zo_eps       = zo_eps
        self.weight_decay = weight_decay
        # Snapshot trainable params *after* PEFT injection
        self._params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        logger.info("MeZOOptimizer: %d trainable tensors", len(self._params))

    def _perturb(self, seed: int, scale: float) -> None:
        """Add scale * z * eps to every trainable parameter (z from seed)."""
        torch.manual_seed(seed)
        for _, p in self._params:
            z = torch.normal(0, 1, size=p.data.size(), device=p.data.device, dtype=p.data.dtype)
            p.data.add_(scale * z * self.zo_eps)

    def step(self, loss_fn: tp.Callable[[], torch.Tensor]) -> float:
        """One MeZO step.

        loss_fn: zero-argument callable returning a scalar loss tensor.
                 Called twice (at θ+ε·z and θ-ε·z) with no side effects.
        Returns the loss value at θ+ε·z for logging.
        """
        seed = int(np.random.randint(1_000_000_000))

        # ── Forward at θ + ε·z ───────────────────────────────────────
        self.model.eval()   # disable dropout for stable gradient estimates
        self._perturb(seed, +1)
        with torch.inference_mode():
            # Cast to float32 before extracting scalar to avoid catastrophic
            # cancellation in (loss1 - loss2) when the model runs in bfloat16/float16.
            # bfloat16 has only ~2 decimal digits of precision; the loss difference
            # is O(zo_eps=1e-3), which falls below the quantization floor at
            # typical loss magnitudes (~0.7), making the gradient estimate pure noise.
            loss1 = loss_fn().float().item()

        # ── Forward at θ - ε·z ───────────────────────────────────────
        self._perturb(seed, -2)   # from θ+ε·z, subtract 2ε·z → θ-ε·z
        with torch.inference_mode():
            loss2 = loss_fn().float().item()

        projected_grad = (loss1 - loss2) / (2 * self.zo_eps)

        # ── Restore θ ────────────────────────────────────────────────
        self._perturb(seed, +1)   # from θ-ε·z, add ε·z → θ

        # ── Parameter update (θ ← θ - lr · projected_grad · z) ──────
        torch.manual_seed(seed)   # regenerate the same z without storing it
        for name, p in self._params:
            z = torch.normal(0, 1, size=p.data.size(), device=p.data.device, dtype=p.data.dtype)
            if "bias" not in name and "norm" not in name.lower():
                p.data.sub_(self.lr * (projected_grad * z + self.weight_decay * p.data))
            else:
                p.data.sub_(self.lr * projected_grad * z)
        logger.debug("[MeZO] update applied. loss_for_log=%.6f",  loss1)
        return loss1


# ─────────────────────────────────────────────────────────────────────────────
# LowDim optimizer
# ─────────────────────────────────────────────────────────────────────────────

class LowDimOptimizer:
    """Low-dimensional zeroth-order optimizer with optional Muon update.

    Ported from ZO-Muon-main/llm/LowDimTrainer.py.

    Core idea: instead of perturbing every parameter with a full random vector
    z ~ N(0,1)  (as MeZO does), restrict perturbations to a low-rank column
    subspace:

        ΔW = P @ u    P: (m, r) orthonormal,  u: (r, n) random Gaussian

    This reduces the effective search space from m*n to r*n dimensions
    (default r=2), making each gradient estimate cheaper while still spanning
    the full output-row space via P.

    The update rule in the (r, n) subspace is then either:
      "sgd"      – apply the gradient directly: G = P @ lowdim_rge
      "muon"     – Newton-Schulz orthogonalisation first: G = P @ NS(lowdim_rge)
      "muon_svd" – SVD orthogonalisation first:           G = P @ SVD_sign(lowdim_rge)

    Newton-Schulz runs on the tiny (r, n) matrix (e.g. (2, 4096)), not the
    full (m, n) matrix, making the Muon step nearly free.

    Two gradient estimation modes:
      multiple_sample=False (default): antithetic ±ε — 2 forward passes
      multiple_sample=True:            one-sided, num_samples directions  — num_samples+1 passes
    """

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float,
        zo_eps: float,
        weight_decay: float,
        rank_r: int,
        step_interval: int,
        multiple_sample: bool,
        num_samples: int,
        zo_optimizer: str,
    ) -> None:
        self.model           = model
        self.lr              = lr
        self.zo_eps          = zo_eps
        self.weight_decay    = weight_decay
        self.rank_r          = rank_r
        self.step_interval   = step_interval
        self.multiple_sample = multiple_sample
        self.num_samples     = num_samples
        self.zo_optimizer    = zo_optimizer.lower()

        self._params     = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self._step       = 0
        self._P: dict[str, torch.Tensor] = {}   # cached orthogonal bases
        self._seeds: list[int]           = []   # one seed per sample (replaces stored u's)
        self._proj_grads: list[float]    = []   # scalar projected gradients

        logger.info(
            "LowDimOptimizer: %d trainable tensors | rank_r=%d | interval=%d | zo_opt=%s | multiple_sample=%s", 
            len(self._params), rank_r, step_interval, zo_optimizer, multiple_sample,
        )

    # ── Internal helpers ────────────────────────────────────────────────────

    @staticmethod
    def _sample_P(m: int, r: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Haar-uniform random orthonormal (m, r) matrix via QR decomposition."""
        # torch.linalg.qr is not implemented on MPS — always QR on CPU then move.
        A = torch.randn(m, r, device=device, dtype=torch.float32)
        Q, R = torch.linalg.qr(A, mode="reduced")
        # Sign-flip diagonal to make distribution Haar-uniform
        signs = torch.sign(torch.diagonal(R))
        signs[signs == 0] = 1.0
        return (Q * signs).to(dtype=dtype)                  # (m, r)

    def _maybe_resample_P(self) -> None:
        """Resample all P matrices once per step_interval steps.

        Called once at the top of step(), so P is identical for all forward
        passes and the update within the same step.
        """
        for name, p in self._params:
            if p.data.ndim >= 2:
                if (self._step % self.step_interval == 0) or (name not in self._P):
                    m = p.data.shape[0]
                    r = min(self.rank_r, m)   # can't exceed the row dimension
                    self._P[name] = self._sample_P(m, r, p.data.device, p.data.dtype)

    def _perturb(self, seed: int, scaling_factor: float) -> None:
        """Apply ΔW = scaling_factor * ε * (P @ u) to all trainable parameters.

        u (and z for 1-D params) are drawn deterministically from `seed`.
        Calling _perturb twice with the same seed and opposite signs exactly
        cancels, just like MeZO does with z.  Nothing is stored here.
        """
        torch.manual_seed(seed)
        for name, p in self._params:
            if p.data.ndim >= 2:
                orig_shape = p.data.shape
                m = orig_shape[0]
                n = p.data.numel() // m
                r = self._P[name].shape[1]
                u = torch.randn(r, n, device=p.data.device, dtype=p.data.dtype)
                p.data.add_((self._P[name] @ u).view(orig_shape), alpha=scaling_factor * self.zo_eps)
            else:
                z = torch.randn_like(p.data)
                p.data.add_(z, alpha=scaling_factor * self.zo_eps)

    def _update(self) -> None:
        """Update parameters by regenerating u/z from stored seeds.

        Mirrors MeZO's seed trick: torch.manual_seed(seed) + the same randn
        calls in the same parameter order reproduce the exact u (or z) used
        during the forward passes, so no direction tensors are stored.

        Pass 1 — accumulate: for each seed, walk all parameters in order
                 (advancing the RNG exactly as _perturb did) and accumulate
                 proj_grad_i * u_i into a small (r, n) buffer per parameter.
        Pass 2 — apply:      apply the optimizer rule and write back to p.data.
        """
        N = len(self._proj_grads)

        # ── Pass 1: accumulate Σᵢ proj_grad_i · u_i for every parameter ─────
        # accum holds (r, n) per 2-D param or (d,) per 1-D param — all tiny.
        accum: dict[str, torch.Tensor] = {
            name: (
                torch.zeros(self._P[name].shape[1], p.data.numel() // p.data.shape[0],
                            device=p.data.device, dtype=p.data.dtype)
                if p.data.ndim >= 2 else torch.zeros_like(p.data)
            )
            for name, p in self._params
        }

        for i, seed in enumerate(self._seeds):
            torch.manual_seed(seed)                         # same state as in _perturb
            for name, p in self._params:                    # same param order as _perturb
                if p.data.ndim >= 2:
                    m = p.data.shape[0]
                    n = p.data.numel() // m
                    r = self._P[name].shape[1]
                    u = torch.randn(r, n, device=p.data.device, dtype=p.data.dtype)
                    accum[name].add_(u, alpha=self._proj_grads[i])
                else:
                    z = torch.randn_like(p.data)
                    accum[name].add_(z, alpha=self._proj_grads[i])

        # ── Pass 2: apply optimizer rule and update weights ───────────────────
        # _dbg_update = (self._step <= 3) or (self._step % 200 == 0)
        # _first_2d_logged = False
        _dbg_update = False
        _first_2d_logged = False

        for name, p in self._params:
            accum[name].div_(N)

            if p.data.ndim >= 2:
                orig_shape = p.data.shape
                P          = self._P[name]
                lowdim_rge = accum[name]                    # (r, n)

                if _dbg_update and not _first_2d_logged:
                    logger.debug(
                        "[LowDim _update step %d] param='%s'  ‖lowdim_rge‖=%.3e",
                        self._step, name, lowdim_rge.float().norm().item(),
                    )

                if self.zo_optimizer == "muon":
                    G = P @ _zeropower_via_newtonschulz5(lowdim_rge)
                elif self.zo_optimizer == "muon_svd":
                    G = P @ _zeropower_via_svd(lowdim_rge)
                else:
                    G = P @ lowdim_rge

                G = G.view(orig_shape)

                if _dbg_update and not _first_2d_logged:
                    _step_size = self.lr * G.float().norm().item()
                    _w_norm    = p.data.float().norm().item()
                    logger.debug(
                        "  ‖G‖=%.3e  lr×‖G‖=%.3e  ‖W‖=%.3e  relative_step=%.3e",
                        G.float().norm().item(), _step_size, _w_norm,
                        _step_size / (_w_norm + 1e-12),
                    )
                    _first_2d_logged = True

                if "bias" not in name and "norm" not in name.lower():
                    G.add_(p.data, alpha=self.weight_decay)
                p.data.add_(G, alpha=-self.lr)

            else:
                grad_est = accum[name]
                if "bias" not in name and "norm" not in name.lower():
                    grad_est.add_(p.data, alpha=self.weight_decay)
                p.data.add_(grad_est, alpha=-1e-7)

    # ── Public interface ─────────────────────────────────────────────────────

    def step(self, loss_fn: tp.Callable[[], torch.Tensor]) -> float:
        """One LowDim ZO step. Returns loss for logging.

        loss_fn: zero-argument callable returning a scalar loss tensor.
        """
        self._step       = self._step + 1
        self._proj_grads = []
        self._seeds      = []
        self.model.eval()

        # Resample P matrices once per step (shared across all forward passes)
        self._maybe_resample_P()

        base_seed = int(np.random.randint(1_000_000_000))

        # _dbg = (self._step <= 3) or (self._step % 200 == 0)
        _dbg = False
        if self.multiple_sample:
            # ── One-sided estimator: (f(θ + ε·ΔW_i) - f(θ)) / ε ────────────
            # num_samples+1 forward passes; lower variance than antithetic
            with torch.inference_mode():
                loss_baseline = loss_fn().float().item()

            if _dbg:
                logger.debug("[LowDim step %d] loss_baseline=%.6f", self._step, loss_baseline)

            # pick the first 2-D param once for perturbation diagnostics
            _diag_result = next(
                ((n, p) for n, p in self._params if p.data.ndim >= 2), None
            )
            _dn: str = _diag_result[0] if _diag_result is not None else ""
            _dp: torch.nn.Parameter = _diag_result[1] if _diag_result is not None else None  # type: ignore[assignment]
            _do_param_dbg = _dbg and _diag_result is not None
            _snap_before: torch.Tensor = torch.empty(0)  # initialised before use when _do_param_dbg

            for i in range(self.num_samples):
                seed_i = base_seed + i
                self._seeds.append(seed_i)

                if _do_param_dbg:
                    _snap_before = _dp.data.clone()

                self._perturb(seed_i, +1)

                if _do_param_dbg:
                    _delta = (_dp.data.float() - _snap_before.float())
                    logger.debug(
                        "  [sample %d] perturb  ‖ΔW‖=%.3e  max|ΔW|=%.3e  (param '%s')",
                        i, _delta.norm().item(), _delta.abs().max().item(), _dn,
                    )

                with torch.inference_mode():
                    loss_perturbed = loss_fn().float().item()
                pg = (loss_perturbed - loss_baseline) / self.zo_eps
                self._proj_grads.append(pg)

                if _dbg:
                    logger.debug(
                        "  [sample %d] loss_perturbed=%.6f  Δloss=%.3e  proj_grad=%.3e",
                        i, loss_perturbed, loss_perturbed - loss_baseline, pg,
                    )

                self._perturb(seed_i, -1)                   # restore exactly

                if _do_param_dbg:
                    _restore_err = (_dp.data.float() - _snap_before.float()).norm().item()
                    logger.debug(
                        "  [sample %d] restore   ‖W_restored−W_orig‖=%.3e",
                        i, _restore_err,
                    )

            if _dbg:
                _nz = sum(g != 0.0 for g in self._proj_grads)
                logger.debug(
                    "[LowDim step %d] proj_grads=%s  (%d/%d nonzero)",
                    self._step, [f"{g:.3e}" for g in self._proj_grads], _nz, len(self._proj_grads),
                )

            loss_for_log = loss_baseline

        else:
            # ── Antithetic estimator: (f(θ+ε·ΔW) - f(θ-ε·ΔW)) / (2ε) ──────
            # 2 forward passes; same seed ensures same ΔW for both passes
            self._seeds.append(base_seed)
            self._perturb(base_seed, +1)
            with torch.inference_mode():
                loss1 = loss_fn().float().item()

            self._perturb(base_seed, -2)                    # → θ - ε·ΔW
            with torch.inference_mode():
                loss2 = loss_fn().float().item()

            pg = (loss1 - loss2) / (2 * self.zo_eps)
            self._proj_grads.append(pg)
            self._perturb(base_seed, +1)                    # restore → θ
            loss_for_log = loss1

            if _dbg:
                logger.debug(
                    "[LowDim step %d] loss1=%.6f  loss2=%.6f  Δloss=%.3e  proj_grad=%.3e",
                    self._step, loss1, loss2, loss1 - loss2, pg,
                )

        self._update()
        logger.debug("[LowDim step %d] update applied. loss_for_log=%.6f", self._step, loss_for_log)
        return loss_for_log


# ─────────────────────────────────────────────────────────────────────────────
# AGZO optimizer
# ─────────────────────────────────────────────────────────────────────────────

class AGZOOptimizer:
    """Activation-Guided Zeroth-Order optimizer.

    Combines AGZO (activation-guided principal subspace) with a low-rank
    Muon-style update rule.

    Parameter split
    ───────────────
    Targeted (q/k/v/out_proj, fc1, fc2, lm_head):
        Basis A ∈ R^{in × r} — top-r right singular vectors of the layer's
        input activation, recomputed every step_interval steps via block
        power iteration.

    Non-targeted (all other 2-D trainable params):
        Basis U ∈ R^{in × r} — Haar-random orthonormal matrix, resampled
        every step_interval steps.

    1-D params (biases): standard MeZO-style Gaussian perturbation.

    Perturbation
    ────────────
        ΔW = ε · R @ A^T     R ~ N(0,1) [out, r],  A [in, r]

    R is never stored; it is regenerated deterministically from a seed.

    Gradient estimation modes
    ─────────────────────────────────────────────────────────
    multiple_sample=False (default): antithetic ±ε — 2 forward passes
        proj_grad = (L(θ + εΔW) − L(θ − εΔW)) / (2ε)

    multiple_sample=True, antithetic_multi=False: one-sided, num_samples directions — num_samples+1 forward passes
        proj_grad_i = (L(θ + εΔW_i) − L(θ)) / ε   averaged over i

    multiple_sample=True, antithetic_multi=True: antithetic per sample — 2*num_samples forward passes
        proj_grad_i = (L(θ + εΔW_i) − L(θ − εΔW_i)) / (2ε)   averaged over i

    Update
    ──────
        G = msign(Σ proj_grad_i · R_i) @ basis^T   ← Muon on the small [out, r] matrix
        θ ← θ − lr · G
    """

    # Selects nn.Linear modules whose input activations guide the basis.
    _LINEAR_REGEX = re.compile(
        r".*model\.decoder\.layers\.[0-9]+\.self_attn\.(?:q|k|v|out)_proj$"
        r"|.*fc[12]$"
        r"|lm_head"
    )

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float,
        zo_eps: float,
        weight_decay: float,
        zo_optimizer: str,
        activation_rank: int = 4,
        haar_rank: int = 2,
        activation_interval: int = 100,
        haar_interval: int = 100,
        multiple_sample: bool = False,
        num_samples: int = 4,
        antithetic_multi: bool = False,
        power_iter_steps: int = 5,
        lozo_nontargeted: bool = False,
        debug: bool = False,
    ) -> None:
        self.model               = model
        self.lr                  = lr
        self.zo_eps              = zo_eps
        self.weight_decay        = weight_decay
        self.zo_optimizer        = zo_optimizer.lower()
        self.activation_rank     = activation_rank
        self.haar_rank           = haar_rank
        self.activation_interval = activation_interval
        self.haar_interval       = haar_interval
        self.multiple_sample     = multiple_sample
        self.num_samples         = num_samples
        self.antithetic_multi    = antithetic_multi
        self.power_iter_steps    = power_iter_steps
        self.lozo_nontargeted    = lozo_nontargeted
        self.debug               = debug

        # ── Identify targeted modules ──────────────────────────────────────
        self._targeted_param_names: set[str] = set()
        self._param_name_to_module: dict[str, torch.nn.Linear] = {}

        for mod_name, mod in model.named_modules():
            if self._LINEAR_REGEX.fullmatch(mod_name) and isinstance(mod, torch.nn.Linear):
                pname = f"{mod_name}.weight"
                self._targeted_param_names.add(pname)
                self._param_name_to_module[pname] = mod

        # All trainable parameters (after PEFT injection)
        self._params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

        # Basis matrices stored as [in_features, rank] for all 2-D params
        self._basis: dict[str, torch.Tensor] = {}

        # Hook state
        self._collecting = False
        self._hooks: list = []
        self._register_hooks()

        self._step = 0

        targeted_2d     = sorted(n for n, p in self._params if p.ndim >= 2 and n in self._targeted_param_names)
        nontargeted_2d  = sorted(n for n, p in self._params if p.ndim >= 2 and n not in self._targeted_param_names)
        n_targeted = len(targeted_2d)

        logger.info(
            "AGZOOptimizer: %d trainable params | %d activation-guided (rank=%d, interval=%d)"
            " | %d haar-random (rank=%d, interval=%d) | zo_opt=%s | multiple_sample=%s | antithetic_multi=%s",
            len(self._params),
            n_targeted, activation_rank, activation_interval,
            len(nontargeted_2d), haar_rank, haar_interval,
            zo_optimizer, multiple_sample, antithetic_multi,
        )
        logger.info("  Activation-guided (targeted) layers:")
        for name in targeted_2d:
            logger.info("    [T] %s", name)
        logger.info("  Haar-random (non-targeted) 2-D layers:")
        for name in nontargeted_2d:
            logger.info("    [H] %s", name)

    def _log(self, level: str, msg: str, *args) -> None:
        """Emit a log message only when debug=True."""
        if self.debug:
            getattr(logger, level)(msg, *args)

    # ── Hook management ────────────────────────────────────────────────────

    def _register_hooks(self) -> None:
        params_dict = dict(self._params)
        for pname, mod in self._param_name_to_module.items():
            param = params_dict.get(pname)
            if param is None:
                continue
            def _make(p: str, par: torch.nn.Parameter):
                def _hook(module, inputs, output):
                    if not self._collecting:
                        return
                    act = next((x for x in inputs if isinstance(x, torch.Tensor)), None)
                    if act is None:
                        return
                    act_2d = act.detach().reshape(-1, act.shape[-1]).float()
                    if not torch.isfinite(act_2d).all():
                        self._log("warning", "[AGZO] Non-finite activation for %s", p)
                        return
                    rank  = max(1, min(self.activation_rank, act_2d.shape[1]))
                    basis = _agzo_power_iteration(act_2d, self.power_iter_steps, rank)
                    basis = basis / (basis.norm(dim=1, keepdim=True) + 1e-12)
                    if not torch.isfinite(basis).all():
                        self._log("warning", "[AGZO] Non-finite basis after power iter for %s", p)
                        return
                    # [in, rank] — matches R @ basis^T convention
                    self._basis[p] = basis.T.to(device=par.device, dtype=par.dtype)
                    self._log("debug", "[AGZO step %d] hook: basis '%s'  shape=%s  ‖basis‖=%.3e",
                              self._step, p, tuple(self._basis[p].shape),
                              self._basis[p].float().norm().item())
                return _hook
            self._hooks.append(mod.register_forward_hook(_make(pname, param)))

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── Basis updates ──────────────────────────────────────────────────────

    def _collect_activation_bases(self, loss_fn: tp.Callable) -> float:
        """One forward pass at θ to update activation-guided bases. Returns the loss.

        Bases are computed inside the forward hooks as each layer fires, so only
        one activation tensor lives in memory at a time (O(1 layer) peak vs O(all layers)).
        Stale targeted bases are cleared first so a hook that fails doesn't leave an
        old basis in place.
        """
        for pname in self._targeted_param_names:
            self._basis.pop(pname, None)

        self._collecting = True
        try:
            with torch.inference_mode():
                loss = loss_fn().float().item()
        finally:
            self._collecting = False

        n_captured = sum(1 for p in self._targeted_param_names if p in self._basis)
        self._log("debug", "[AGZO step %d] collect_bases: loss=%.6f  captured %d/%d targeted bases",
                  self._step, loss, n_captured, len(self._targeted_param_names))
        return loss

    def _resample_random_bases(self) -> None:
        """Resample bases for non-targeted 2-D parameters.

        Haar mode (default): Haar-distributed orthonormal basis via QR — better-conditioned
        perturbations with no column correlation.

        LOZO mode (lozo_nontargeted=True): raw i.i.d. Gaussian basis, matching the fixed-v
        component in LOZO (LOZOTrainer). Cheaper (no QR) but columns are not orthonormal.
        """
        for name, p in self._params:
            if p.ndim >= 2 and name not in self._targeted_param_names:
                in_features = p.shape[1]
                rank = max(1, min(self.haar_rank, in_features))
                if self.lozo_nontargeted:
                    v = torch.randn(in_features, rank, dtype=torch.float32)
                    self._basis[name] = v.to(device=p.device, dtype=p.dtype)
                else:
                    A = torch.randn(in_features, rank, dtype=torch.float32)
                    Q, R = torch.linalg.qr(A, mode="reduced")
                    signs = torch.sign(torch.diagonal(R))
                    signs[signs == 0] = 1.0
                    self._basis[name] = (Q * signs).to(device=p.device, dtype=p.dtype)
                if not torch.isfinite(self._basis[name]).all():
                    self._log("warning", "[AGZO] Non-finite basis after QR for %s", name)

    # ── Perturbation ───────────────────────────────────────────────────────

    def _perturb(self, seed: int, scaling_factor: float) -> None:
        """Apply ΔW = scaling_factor * eps * R @ basis^T to every trainable param."""
        torch.manual_seed(seed)
        first_2d: tuple[str, torch.Tensor] | None = None
        for name, p in self._params:
            if p.ndim >= 2 and name in self._basis:
                basis = self._basis[name]                  # [in, rank]
                R     = torch.randn(p.shape[0], basis.shape[1], device=p.device, dtype=p.dtype)
                delta = R @ basis.T
                if first_2d is None:
                    first_2d = (name, delta)
                p.data.add_(delta, alpha=scaling_factor * self.zo_eps)
            else:
                z = torch.randn_like(p.data)
                p.data.add_(z, alpha=scaling_factor * self.zo_eps)

        if first_2d is not None:
            name, delta = first_2d
            self._log("debug", "[AGZO step %d] _perturb(scale=%+.0f): first 2D param='%s'  "
                      "‖ΔW‖=%.3e  max|ΔW|=%.3e",
                      self._step, scaling_factor, name,
                      delta.float().norm().item(), delta.float().abs().max().item())

    # ── Update ─────────────────────────────────────────────────────────────

    def _update(self, samples: list[tuple[int, float]]) -> None:
        """Accumulate gradient estimates across all samples then apply the update.

        samples: list of (seed, proj_grad) — one entry per forward-pass pair.
        For each 2-D param we accumulate Σ proj_grad_i · R_i into a [out, rank]
        buffer, apply Muon (targeted layers only), then project back via basis^T.
        Haar-random (non-targeted) layers skip Muon and use G_lowrank directly.
        For 1-D params we accumulate into a gradient vector directly.
        """
        N = len(samples)

        # ── Accumulate ─────────────────────────────────────────────────────
        accum_2d: dict[str, torch.Tensor] = {}   # [out, rank] per 2-D param
        accum_1d: dict[str, torch.Tensor] = {}   # same shape as param per 1-D

        for seed, proj_grad in samples:
            torch.manual_seed(seed)
            for name, p in self._params:
                if p.ndim >= 2 and name in self._basis:
                    basis = self._basis[name]              # [in, rank]
                    R     = torch.randn(p.shape[0], basis.shape[1], device=p.device, dtype=p.dtype)
                    if name not in accum_2d:
                        accum_2d[name] = torch.zeros_like(R)
                    accum_2d[name].add_(R, alpha=proj_grad)
                else:
                    z = torch.randn_like(p.data)
                    if name not in accum_1d:
                        accum_1d[name] = torch.zeros_like(p.data)
                    accum_1d[name].add_(z, alpha=proj_grad)

        # ── Apply update ────────────────────────────────────────────────────
        for name, p in self._params:
            if p.ndim >= 2 and name in self._basis:
                basis     = self._basis[name]
                G_lowrank = accum_2d[name] / N             # [out, rank]
                is_layer0 = "layers.0." in name

                if is_layer0:
                    self._log("debug", "[AGZO _update step %d] '%s'  ‖G_lowrank‖=%.3e  finite=%s",
                              self._step, name, G_lowrank.float().norm().item(),
                              torch.isfinite(G_lowrank).all().item())


                if self.zo_optimizer == "muon":
                    G_lowrank = _zeropower_via_newtonschulz5(G_lowrank)
                elif self.zo_optimizer == "muon_svd":
                    G_lowrank = _zeropower_via_svd(G_lowrank)
                else:
                    G_lowrank = G_lowrank

                if not torch.isfinite(G_lowrank).all():
                    self._log("warning", "[AGZO _update] Non-finite G_lowrank for '%s' after zeropower", name)
                G = G_lowrank @ basis.T                    # [out, in]

                if not torch.isfinite(G).all():
                    self._log("warning", "[AGZO _update] Non-finite G for '%s' after msign+project  "
                              "‖G‖=%.3e", name, G.float().norm().item())
                elif is_layer0:
                    self._log("debug", "[AGZO _update step %d] '%s'  ‖G‖=%.3e  lr×‖G‖=%.3e",
                              self._step, name, G.float().norm().item(),
                              self.lr * G.float().norm().item())

                if "bias" not in name and "norm" not in name.lower():
                    G.add_(p.data, alpha=self.weight_decay)
                
                if name in self._targeted_param_names:
                    p.data.add_(G, alpha=-self.lr)
                else:
                    p.data.add_(G, alpha=-self.lr)

                if not torch.isfinite(p.data).all():
                    self._log("warning", "[AGZO _update] Non-finite weights after update: '%s'", name)

            else:
                grad_est = accum_1d[name] / N
                if "bias" not in name and "norm" not in name.lower():
                    grad_est.add_(p.data, alpha=self.weight_decay)
                p.data.add_(grad_est, alpha=-1e-7)

    # ── Public interface ───────────────────────────────────────────────────

    def step(self, loss_fn: tp.Callable[[], torch.Tensor]) -> float:
        """One AGZO step. Returns loss for logging.

        multiple_sample=False:                    antithetic ±ε,             2            forward passes.
        multiple_sample=True, antithetic_multi=False: one-sided,             num_samples+1 forward passes.
        multiple_sample=True, antithetic_multi=True:  antithetic per sample, 2*num_samples forward passes.
        """
        self._step += 1
        self.model.eval()

        # Refresh bases independently on their own intervals.
        # _collect_activation_bases runs a forward pass at θ and returns the loss —
        # reuse it as loss_baseline to avoid a redundant forward pass on multiple_sample steps.
        cached_baseline: float | None = None
        refresh_activation = self._step == 1 or self._step % self.activation_interval == 0
        refresh_haar       = self._step == 1 or self._step % self.haar_interval == 0

        if refresh_activation:
            cached_baseline = self._collect_activation_bases(loss_fn)
        if refresh_haar:
            self._resample_random_bases()

        base_seed = int(np.random.randint(1_000_000_000))
        samples: list[tuple[int, float]] = []

        if self.multiple_sample:
            if self.antithetic_multi:
                # ── Antithetic per sample: (L(θ + εΔW_i) − L(θ − εΔW_i)) / (2ε) ──
                loss_for_log: float = cached_baseline if cached_baseline is not None else float("nan")
                for i in range(self.num_samples):
                    seed_i = base_seed + i
                    self._perturb(seed_i, +1)
                    with torch.inference_mode():
                        loss_plus = loss_fn().float().item()
                    self._perturb(seed_i, -2)              # → θ − εΔW_i
                    with torch.inference_mode():
                        loss_minus = loss_fn().float().item()
                    pg = (loss_plus - loss_minus) / (2 * self.zo_eps)
                    samples.append((seed_i, pg))
                    self._log("debug",
                              "[AGZO step %d]   antithetic_multi sample %d: "
                              "loss_plus=%.6f  loss_minus=%.6f  Δloss=%.3e  proj_grad=%.3e",
                              self._step, i, loss_plus, loss_minus, loss_plus - loss_minus, pg)
                    self._perturb(seed_i, +1)              # restore θ
                    if i == 0:
                        loss_for_log = loss_plus
            else:
                # ── One-sided: (L(θ + εΔW_i) − L(θ)) / ε ───────────────────
                if cached_baseline is not None:
                    loss_baseline = cached_baseline
                else:
                    with torch.inference_mode():
                        loss_baseline = loss_fn().float().item()

                self._log("debug", "[AGZO step %d] multiple_sample baseline=%.6f", self._step, loss_baseline)

                for i in range(self.num_samples):
                    seed_i = base_seed + i
                    self._perturb(seed_i, +1)
                    with torch.inference_mode():
                        loss_i = loss_fn().float().item()
                    pg = (loss_i - loss_baseline) / self.zo_eps
                    samples.append((seed_i, pg))
                    self._log("debug", "[AGZO step %d]   sample %d: loss=%.6f  Δloss=%.3e  proj_grad=%.3e",
                              self._step, i, loss_i, loss_i - loss_baseline, pg)
                    self._perturb(seed_i, -1)              # restore θ

                loss_for_log = loss_baseline

        else:
            # ── Antithetic: (L(θ + εΔW) − L(θ − εΔW)) / (2ε) ──────────
            self._perturb(base_seed, +1)
            with torch.inference_mode():
                loss1 = loss_fn().float().item()

            self._perturb(base_seed, -2)                   # → θ − εΔW
            with torch.inference_mode():
                loss2 = loss_fn().float().item()

            pg = (loss1 - loss2) / (2 * self.zo_eps)
            samples.append((base_seed, pg))
            self._log("debug", "[AGZO step %d] antithetic: loss1=%.6f  loss2=%.6f  Δloss=%.3e  proj_grad=%.3e",
                      self._step, loss1, loss2, loss1 - loss2, pg)
            self._perturb(base_seed, +1)                   # restore θ

            loss_for_log = loss1

        self._update(samples)
        logger.debug("[AGZO step %d] update applied. loss_for_log=%.6f", self._step, loss_for_log)
        return loss_for_log


# ─────────────────────────────────────────────────────────────────────────────
# LOZO optimizer
# ─────────────────────────────────────────────────────────────────────────────

class LOZOOptimizer:
    """Low-Rank Zeroth-Order optimizer.

    Ported from ZO-Muon-main (vit/zo_optimizer.py + llm/LOZOTrainer.py).

    For each 2-D (or higher) parameter the perturbation direction is:
        ΔW = u @ v^T    u ~ N(0,I) [m, r],  v [n, r] cached

    v is fixed for step_interval steps then resampled.  u is fresh every call.
    The perturbation is reshaped back to the original parameter shape.

    Gradient estimate (note the rank_r denominator — different from MeZO):
        proj_grad = (L(θ + εΔW) − L(θ − εΔW)) / (2 * ε * rank_r)

    1-D params (biases, norms) use standard MeZO-style Gaussian perturbation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float,
        zo_eps: float,
        weight_decay: float,
        rank_r: int = 2,
        step_interval: int = 100,
    ) -> None:
        self.model         = model
        self.lr            = lr
        self.zo_eps        = zo_eps
        self.weight_decay  = weight_decay
        self.rank_r        = rank_r
        self.step_interval = step_interval

        self._params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self._step = 0

        # Pre-populate v for all 2-D params so that `name not in self._v` is never
        # True inside step().  Without this, the very first step has an inconsistency:
        # _perturb(+1) populates self._v, but _perturb(-2) and _perturb(+1) find it
        # already set and skip the v-generation RNG advance, drawing u from the wrong
        # RNG position (= v's position).  The model is then NOT restored to θ and a
        # residual O(eps * ||u-v|| * ||v||) persists in the weights, corrupting training
        # from the very first step.
        self._v: dict[str, torch.Tensor] = {}
        for pname, p in self._params:
            if p.ndim >= 2:
                n = p.data.numel() // p.data.shape[0]
                self._v[pname] = torch.randn(n, self.rank_r, device=p.device, dtype=p.dtype)

        logger.info(
            "LOZOOptimizer: %d trainable tensors | rank_r=%d | step_interval=%d",
            len(self._params), rank_r, step_interval,
        )

    def _perturb(self, seed: int, scaling_factor: float) -> None:
        """Apply ΔW = scaling_factor * eps * (u @ v^T).view(orig_shape) to every param.

        v_fresh is always generated from the RNG before u so that the RNG
        consumption sequence is identical between _perturb and _update.
        """
        torch.manual_seed(seed)
        for name, p in self._params:
            if p.ndim >= 2:
                orig_shape = p.data.shape
                m = orig_shape[0]
                n = p.data.numel() // m
                if self._step % self.step_interval == 0 or name not in self._v:
                    self._v[name] = torch.randn(n, self.rank_r, device=p.device, dtype=p.dtype)
                v = self._v[name]
                u = torch.randn(m, self.rank_r, device=p.device, dtype=p.dtype)
                p.data.add_((u @ v.T).view(orig_shape), alpha=scaling_factor * self.zo_eps)
            else:
                z = torch.randn_like(p.data)
                p.data.add_(z, alpha=scaling_factor * self.zo_eps)

    def _update(self, seed: int, projected_grad: float) -> None:
        """Reconstruct u from seed, then apply the SGD update."""
        torch.manual_seed(seed)
        for name, p in self._params:
            if p.ndim >= 2:
                orig_shape = p.data.shape
                m = orig_shape[0]
                n = p.data.numel() // m
                # Advance RNG past v only when v was generated during _perturb
                if self._step % self.step_interval == 0 or name not in self._v:
                    torch.randn(n, self.rank_r, device=p.device, dtype=p.dtype)
                v = self._v[name]
                u = torch.randn(m, self.rank_r, device=p.device, dtype=p.dtype)
                G = (projected_grad * (u @ v.T)).view(orig_shape)
                if "bias" not in name and "norm" not in name.lower():
                    p.data.sub_(self.lr * (G + self.weight_decay * p.data))
                else:
                    p.data.sub_(self.lr * G)
            else:
                z = torch.randn_like(p.data)
                G = projected_grad * z
                if "bias" not in name and "norm" not in name.lower():
                    p.data.sub_(self.lr * (G + self.weight_decay * p.data))
                else:
                    p.data.sub_(1e-7 * G)

    def step(self, loss_fn: tp.Callable[[], torch.Tensor]) -> float:
        """One LOZO step. Returns the loss at θ + εΔW for logging."""
        self._step += 1
        self.model.eval()

        seed = int(np.random.randint(1_000_000_000))

        self._perturb(seed, +1)
        with torch.inference_mode():
            loss1 = loss_fn().float().item()

        self._perturb(seed, -2)
        with torch.inference_mode():
            loss2 = loss_fn().float().item()

        projected_grad = (loss1 - loss2) / (2 * self.zo_eps * self.rank_r)

        self._perturb(seed, +1)  # restore θ
        self._update(seed, projected_grad)
        logger.debug("[LOZO step %d] update applied. loss_for_log=%.6f", self._step, loss1)
        return loss1


# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Gradient + activation snapshot (step 200)
# ─────────────────────────────────────────────────────────────────────────────

def _capture_gradient_snapshot(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    option_lens: list[int],
    device: torch.device,
    pad_token_id: int,
    layers: tuple[int, ...] = (1, 4, 8),
    activation_rank: int = 10,
    power_iter_steps: int = 5,
    save_dir: str = "snapshots",
) -> None:
    """At step 200: record q_proj gradients and rank-10 activation bases for chosen layers.

    For each layer index in `layers` this saves two tensors:
      <save_dir>/layer<N>_q_proj_grad.pt     — gradient of q_proj.weight  [out, in]
      <save_dir>/layer<N>_q_proj_A_rank10.pt — activation basis A          [in, rank]

    The gradient is taken from a fresh forward+backward pass on the current batch so
    that the snapshot is always consistent regardless of optimizer type.
    The A matrix is the top-`activation_rank` right singular vectors of the layer's
    input activation, computed via block power iteration (same as AGZOOptimizer).
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    # Identify the target modules
    target_modules: dict[int, torch.nn.Linear] = {}
    for layer_idx in layers:
        mod_path = f"model.decoder.layers.{layer_idx}.self_attn.q_proj"
        mod = model
        try:
            for attr in mod_path.split("."):
                mod = getattr(mod, attr)
            target_modules[layer_idx] = mod  # type: ignore[assignment]
        except AttributeError:
            logger.warning("Snapshot: module '%s' not found — skipping", mod_path)

    # Register hooks to capture q_proj input activations during forward
    captured_acts: dict[int, torch.Tensor] = {}

    def _make_hook(layer_idx: int):
        def _hook(module, inputs, output):
            act = next((x for x in inputs if isinstance(x, torch.Tensor)), None)
            if act is not None:
                captured_acts[layer_idx] = act.detach().float()
        return _hook

    hooks = [mod.register_forward_hook(_make_hook(idx)) for idx, mod in target_modules.items()]

    try:
        # Fresh forward + backward on this batch so .grad is populated
        for _, p in model.named_parameters():
            if p.grad is not None:
                p.grad = None

        model.train()
        loss = lm_loss(model, input_ids, option_lens, device, pad_token_id)
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    # Save gradients and A matrices
    param_dict = dict(model.named_parameters())
    for layer_idx in layers:
        pname = f"model.decoder.layers.{layer_idx}.self_attn.q_proj.weight"
        param = param_dict.get(pname)

        # ── gradient ──────────────────────────────────────────────────────────
        if param is not None and param.grad is not None:
            grad = param.grad.detach().float().cpu()
            path = os.path.join(save_dir, f"layer{layer_idx}_q_proj_grad.pt")
            torch.save(grad, path)
            logger.info("Snapshot: saved gradient %s  shape=%s  norm=%.4e",
                        path, tuple(grad.shape), grad.norm().item())
        else:
            logger.warning("Snapshot: no gradient found for %s", pname)

        # ── activation basis A ────────────────────────────────────────────────
        act = captured_acts.get(layer_idx)
        if act is not None:
            act_2d = act.reshape(-1, act.shape[-1])   # [tokens, hidden]
            A = _agzo_power_iteration(act_2d, power_iter_steps, activation_rank)  # [rank, hidden]
            A = A / (A.norm(dim=1, keepdim=True) + 1e-12)
            A = A.T.cpu()                              # [hidden, rank]  — matches AGZO convention
            path = os.path.join(save_dir, f"layer{layer_idx}_q_proj_A_rank{activation_rank}.pt")
            torch.save(A, path)
            logger.info("Snapshot: saved A basis   %s  shape=%s  norm=%.4e",
                        path, tuple(A.shape), A.norm().item())
        else:
            logger.warning("Snapshot: no activation captured for layer %d", layer_idx)

    # Clean up gradients so the subsequent optimizer step isn't polluted
    for _, p in model.named_parameters():
        if p.grad is not None:
            p.grad = None


# ─────────────────────────────────────────────────────────────────────────────
# Gradient–activation alignment diagnostics
# ─────────────────────────────────────────────────────────────────────────────

_ALIGNMENT_LAYERS: tuple[int, ...] = (1, 12, 25, 35)
_alignment_csv_initialized: set[Path] = set()


def _log_gradient_alignment(
    model: torch.nn.Module,
    optimizer: "AGZOOptimizer",
    input_ids: torch.Tensor,
    option_lens: list[int],
    device: torch.device,
    pad_token_id: int,
    step: int,
) -> None:
    """Log ||G@A||_F^2 / ||G||_F^2 for q_proj at _ALIGNMENT_LAYERS to wandb.

    G  = true gradient of q_proj.weight (backward pass at current θ)
    A  = activation basis held by the AGZO optimizer  [in_features, rank]
    baseline = rank / in_features — expected ratio for a uniformly random
               rank-r subspace (by symmetry of the Haar measure).

    Logs two series per layer so they can be overlaid in a single wandb panel:
      alignment/layer<N>_q_proj_ratio    — actual capture fraction
      alignment/layer<N>_q_proj_baseline — random-subspace baseline (r/n)

    Also appends each measurement to plots/alignment_ar<activation_rank>.csv
    so that runs with different activation_rank values produce separate files.

    Requires an active wandb run; skips silently if none is found.
    WARNING: runs a full backward pass — peak VRAM will be higher than
    during normal ZO training. Enable only for debugging.
    """
    import csv

    import wandb
    if wandb.run is None:
        logger.warning("agzo_alignment_log=True but no active wandb run — skipping")
        return

    # Clear any stale gradients before the diagnostic backward pass
    for p in model.parameters():
        p.grad = None

    model.train()
    loss = lm_loss(model, input_ids, option_lens, device, pad_token_id)
    loss.backward()
    model.eval()

    param_dict = dict(model.named_parameters())
    log_dict: dict[str, float] = {}

    activation_rank: int = optimizer.activation_rank
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)
    csv_path = plots_dir / f"alignment_ar{activation_rank}.csv"
    first_write = csv_path not in _alignment_csv_initialized
    if first_write:
        _alignment_csv_initialized.add(csv_path)

    csv_rows: list[dict[str, object]] = []

    for layer_idx in _ALIGNMENT_LAYERS:
        for proj in ("q_proj", "k_proj", "v_proj"):
            pname = f"model.decoder.layers.{layer_idx}.self_attn.{proj}.weight"
            param = param_dict.get(pname)
            if param is None or param.grad is None:
                continue
            if pname not in optimizer._basis:
                continue

            G = param.grad.detach().float()               # [out, in]
            A = optimizer._basis[pname].detach().float()  # [in, rank]
            r, n = A.shape[1], A.shape[0]

            g_norm_sq = G.norm().item() ** 2
            if g_norm_sq < 1e-30:
                continue

            GA = G @ A                                    # [out, rank]
            ratio    = GA.norm().item() ** 2 / g_norm_sq
            baseline = r / n                              # E[ratio] under random A

            tag = f"alignment/layer{layer_idx}_{proj}"
            log_dict[f"{tag}_ratio"]    = ratio
            log_dict[f"{tag}_baseline"] = baseline

            csv_rows.append({
                "step":            step,
                "layer":           layer_idx,
                "proj":            proj,
                "activation_rank": activation_rank,
                "ratio":           ratio,
                "baseline":        baseline,
            })

    # Clean up so the ZO step that follows sees no stale gradients
    for p in model.parameters():
        p.grad = None

    if log_dict:
        wandb.log(log_dict, step=step)

    if csv_rows:
        mode = "w" if first_write else "a"
        fieldnames = ["step", "layer", "proj", "activation_rank", "ratio", "baseline"]
        with csv_path.open(mode, newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if first_write:
                writer.writeheader()
            writer.writerows(csv_rows)


# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def _train_step_adamw(optimizer, model, input_ids, option_lens, device, pad_token_id) -> float:
    optimizer.zero_grad()
    loss = lm_loss(model, input_ids, option_lens, device, pad_token_id)
    if not torch.isfinite(loss):
        logger.warning("Non-finite loss before backward: %.6f — skipping step", loss.item())
        return loss.item()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], max_norm=1.0
    )
    optimizer.step()
    return loss.item()


def _train_step_mezo(optimizer: MeZOOptimizer, model, input_ids, option_lens, device, pad_token_id) -> float:
    return optimizer.step(lambda: lm_loss(model, input_ids, option_lens, device, pad_token_id))


def _train_step_lowdim(optimizer: LowDimOptimizer, model, input_ids, option_lens, device, pad_token_id) -> float:
    return optimizer.step(lambda: lm_loss(model, input_ids, option_lens, device, pad_token_id))


def _train_step_lozo(optimizer: LOZOOptimizer, model, input_ids, option_lens, device, pad_token_id) -> float:
    return optimizer.step(lambda: lm_loss(model, input_ids, option_lens, device, pad_token_id))


def _train_step_agzo(optimizer: AGZOOptimizer, model, input_ids, option_lens, device, pad_token_id) -> float:
    return optimizer.step(lambda: lm_loss(model, input_ids, option_lens, device, pad_token_id))


def _infinite(loader: DataLoader):
    """Cycle through a DataLoader indefinitely."""
    while True:
        yield from loader


def train(
    model: torch.nn.Module,
    train_loader: DataLoader,
    candidate_batches: list[CandidateBatch],
    dev_samples: list[Sample],
    task: TaskSpec,
    tokenizer,
    optimizer: torch.optim.Optimizer | MeZOOptimizer | LowDimOptimizer | LOZOOptimizer | AGZOOptimizer,
    cfg: FinetuneConfig,
    device: torch.device,
) -> tuple[float, float, float, int, list[dict], list[dict], float]:
    is_mezo    = isinstance(optimizer, MeZOOptimizer)
    is_lowdim  = isinstance(optimizer, LowDimOptimizer)
    is_lozo    = isinstance(optimizer, LOZOOptimizer)
    is_agzo    = isinstance(optimizer, AGZOOptimizer)
    pad_tok_id = tokenizer.pad_token_id
    step       = 0
    rng        = np.random.RandomState(cfg.seed)  # fixed seed → same samples each eval

    import wandb as _wandb_module
    _wandb_run = _wandb_module.run  # None when wandb was never init'd

    best_dev_acc        = 0.0
    final_train_loss    = float("nan")
    total_training_time = 0.0
    peak_train_vram_mb  = 0.0   # max VRAM seen during training steps only (excludes eval)

    train_log: list[dict] = []   # {"step", "loss"} for every training step
    eval_log:  list[dict] = []   # {"step", "val_acc", "elapsed_s"} at every eval_steps

    Capture_snapshots : bool = False

    for input_ids, option_lens in _infinite(train_loader):
        input_ids = input_ids.to(device)   # move once; lambda captures the GPU tensor
        model.train()
        t0 = time.time()

        if is_mezo:
            loss = _train_step_mezo(optimizer, model, input_ids, option_lens, device, pad_tok_id)  # type: ignore[arg-type]
        elif is_lowdim:
            loss = _train_step_lowdim(optimizer, model, input_ids, option_lens, device, pad_tok_id)  # type: ignore[arg-type]
        elif is_lozo:
            loss = _train_step_lozo(optimizer, model, input_ids, option_lens, device, pad_tok_id)  # type: ignore[arg-type]
        elif is_agzo:
            loss = _train_step_agzo(optimizer, model, input_ids, option_lens, device, pad_tok_id)  # type: ignore[arg-type]
        else:
            loss = _train_step_adamw(optimizer, model, input_ids, option_lens, device, pad_tok_id)

        step += 1
        final_train_loss = loss

        if (is_agzo
                and cfg.optimizer.agzo_alignment_log
                and step % cfg.optimizer.agzo_alignment_interval == 0):
            _log_gradient_alignment(
                model, optimizer, input_ids, option_lens, device, pad_tok_id, step,  # type: ignore[arg-type]
            )

        # Accumulate wall-clock time only after warmup to exclude compilation overhead
        if step > WARMUP_STEPS:
            total_training_time += time.time() - t0

        train_log.append({"step": step, "loss": loss, "elapsed_s": total_training_time})
        if _wandb_run is not None:
            _wandb_run.log({"train/loss": loss, "train/lr": optimizer.lr}, step=step)  # type: ignore[union-attr]
        
        # if step == 200 and Capture_snapshots:
        #     logger.info("Step 200: capturing q_proj gradient + activation snapshot...")
        #     _capture_gradient_snapshot(
        #         model, input_ids, option_lens, device, pad_tok_id,
        #         layers=(1, 4, 8),
        #         activation_rank=30,
        #         power_iter_steps=5,
        #         save_dir="snapshots/step200",
        #     )

        if step % cfg.eval_steps == 0 or step == cfg.max_steps:
            # Snapshot the training-only peak before eval inflates the counter,
            # then discard whatever eval allocates by resetting again after.
            if device.type == "cuda":
                peak_train_vram_mb = max(
                    peak_train_vram_mb,
                    torch.cuda.max_memory_allocated(device) / 1024**2,
                )
                torch.cuda.reset_peak_memory_stats(device)
            acc, all_scores = evaluate(model, candidate_batches, dev_samples, device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if acc > best_dev_acc:
                best_dev_acc = acc
            eval_log.append({"step": step, "val_acc": acc, "elapsed_s": total_training_time})
            if _wandb_run is not None:
                _wandb_run.log({"eval/accuracy": acc, "eval/best_accuracy": best_dev_acc}, step=step)
            logger.info("step %05d | loss %.4f | dev acc %.2f%% | best %.2f%% | elapsed %.0fs",
                        step, loss, acc * 100, best_dev_acc * 100, total_training_time)
            show_predictions(all_scores, dev_samples, task, n=4, rng=rng)

        if step >= cfg.max_steps:
            break
        if step > WARMUP_STEPS and total_training_time >= TIME_BUDGET:
            logger.info("Time budget of %ds reached after %d steps.", TIME_BUDGET, step)
            break

    return best_dev_acc, final_train_loss, total_training_time, step, train_log, eval_log, peak_train_vram_mb


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_run_dir(cfg: "FinetuneConfig", base: str = "results") -> Path:
    """Build a deterministic results directory from the run config.

    Structure: results/{arch}/{dataset}/{run_name}/

    run_name: {optimizer}_{bs}_{lr}_{rank_r}_{multiple_sample}_{num_samples}
              [agzo only] _{power_iter_steps}_{activation_rank}_{haar_rank}
                          _{activation_interval}_{haar_interval}
    """
    arch    = cfg.model.name.split("/")[-1]
    dataset = cfg.data.task
    opt     = cfg.optimizer

    run_name = (
        f"{opt.type}"
        f"_bs{cfg.data.batch_size}"
        f"_lr{opt.lr}"
        f"_r{opt.rank_r}"
        f"_ms{int(opt.multiple_sample)}"
        f"_ns{opt.num_samples}"
        f"_s{cfg.seed}"
    )
    if opt.type == "agzo":
        run_name += (
            f"_pi{opt.agzo_power_iter_steps}"
            f"_ar{opt.agzo_activation_rank}"
            f"_hr{opt.agzo_haar_rank}"
            f"_ai{opt.agzo_activation_interval}"
            f"_hi{opt.agzo_haar_interval}"
        )

    return Path(base) / arch / dataset / run_name


def run(config: FinetuneConfig, config_path: str | None = None) -> None:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = _get_device()
    logger.info("Device: %s | PEFT: %s | Optimizer: %s", device, config.model.peft, config.optimizer.type)

    if config.use_wandb or config.optimizer.agzo_alignment_log:
        import wandb
        opt = config.optimizer
        _wandb_run_name = (
            f"{config.data.task}"
            f"_{opt.type}"
            f"_lr{opt.lr}"
            f"_wd{opt.weight_decay}"
            f"_ns{opt.num_samples}"
            f"_ar{opt.agzo_activation_rank}"
            f"_hr{opt.agzo_haar_rank}"
            f"_ai{opt.agzo_activation_interval}"
            f"_hi{opt.agzo_haar_interval}"
            f"_s{config.seed}"
        )
        wandb.init(
            project="finetunellm",
            name=_wandb_run_name,
            config=dataclasses.asdict(config),
        )

    # 1. Resolve task
    task_name = config.data.task.lower()
    if task_name not in TASK_REGISTRY:
        raise ValueError(f"Unknown task '{task_name}'. Supported: {sorted(TASK_REGISTRY)}")
    task = TASK_REGISTRY[task_name]
    logger.info("Task: %s | candidates: %s", task.name, task.candidates)

    # 2. Load train / dev subsets
    logger.info("Loading %s...", task.name.upper())
    train_samples = _load_task_data(task_name, "train",      config.data.num_train, config.data.seed)
    dev_samples   = _load_task_data(task_name, "validation", config.data.num_dev,   config.data.seed + 1)
    logger.info("Train: %d samples | Dev: %d samples", len(train_samples), len(dev_samples))

    # 3. Load OPT and inject PEFT (LoRA / prefix / nothing)
    model, tokenizer = load_model(config.model)
    model.to(device)  # type: ignore[arg-type]

    # 4. Pre-compute padded dev batches — done once, reused by every evaluate() call
    logger.info("Pre-computing evaluation batches...")
    candidate_batches = precompute_candidate_batches(dev_samples, task, tokenizer, config.data.max_length, device)

    # 5. Build DataLoader
    train_loader = build_dataloader(train_samples, task, tokenizer, config.data, shuffle=True)

    # 5. Build optimizer *after* PEFT so requires_grad flags are already set
    opt_cfg = config.optimizer
    optimizer: torch.optim.Optimizer | MeZOOptimizer | LowDimOptimizer | LOZOOptimizer | AGZOOptimizer
    if opt_cfg.type == "adamw":
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.weight_decay,
        )
    elif opt_cfg.type == "lowdim":
        optimizer = LowDimOptimizer(
            model,
            lr=opt_cfg.lr,
            zo_eps=opt_cfg.zo_eps,
            weight_decay=opt_cfg.weight_decay,
            rank_r=opt_cfg.rank_r,
            step_interval=opt_cfg.step_interval,
            multiple_sample=opt_cfg.multiple_sample,
            num_samples=opt_cfg.num_samples,
            zo_optimizer=opt_cfg.zo_optimizer,
        )
    elif opt_cfg.type == "lozo":
        optimizer = LOZOOptimizer(
            model,
            lr=opt_cfg.lr,
            zo_eps=opt_cfg.zo_eps,
            weight_decay=opt_cfg.weight_decay,
            rank_r=opt_cfg.rank_r,
            step_interval=opt_cfg.step_interval,
        )
    elif opt_cfg.type == "agzo":
        optimizer = AGZOOptimizer(
            model,
            lr=opt_cfg.lr,
            zo_eps=opt_cfg.zo_eps,
            weight_decay=opt_cfg.weight_decay,
            zo_optimizer=opt_cfg.zo_optimizer,
            activation_rank=opt_cfg.agzo_activation_rank,
            haar_rank=opt_cfg.agzo_haar_rank,
            activation_interval=opt_cfg.agzo_activation_interval,
            haar_interval=opt_cfg.agzo_haar_interval,
            multiple_sample=opt_cfg.multiple_sample,
            num_samples=opt_cfg.num_samples,
            antithetic_multi=opt_cfg.antithetic_multi,
            power_iter_steps=opt_cfg.agzo_power_iter_steps,
            lozo_nontargeted=opt_cfg.agzo_lozo_nontargeted,
            debug=opt_cfg.agzo_debug,
        )
    else:  # "mezo"
        optimizer = MeZOOptimizer(
            model,
            lr=opt_cfg.lr,
            zo_eps=opt_cfg.zo_eps,
            weight_decay=opt_cfg.weight_decay,
        )

    # 6. Baseline accuracy before any training
    acc_before, _ = evaluate(model, candidate_batches, dev_samples, device)
    logger.info("Before training | dev acc %.2f%%", acc_before * 100)

    # 7. Train
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    best_dev_acc, final_train_loss, training_seconds, num_steps, train_log, eval_log, peak_mb = train(
        model, train_loader, candidate_batches, dev_samples, task, tokenizer, optimizer, config, device
    )
    total_seconds = time.time() - t_start
    # peak_mb already excludes eval VRAM (snapshots taken and reset around each evaluate() call)

    # 8. Print machine-readable summary
    summary = {
        "best_dev_acc":     best_dev_acc,
        "final_train_loss": final_train_loss,
        "training_seconds": round(training_seconds, 1),
        "total_seconds":    round(total_seconds, 1),
        "peak_vram_mb":     round(peak_mb, 1),
        "num_steps":        num_steps,
    }
    print("---")
    print(f"best_dev_acc:     {best_dev_acc:.6f}")
    print(f"final_train_loss: {final_train_loss:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_vram_mb:     {peak_mb:.1f}")
    print(f"num_steps:        {num_steps}")

    # 9. Save results
    run_dir = _build_run_dir(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving results to %s", run_dir)

    with open(run_dir / "train_loss.json", "w") as f:
        json.dump(train_log, f)

    with open(run_dir / "eval_results.json", "w") as f:
        json.dump(eval_log, f)

    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if config_path is not None:
        import shutil
        shutil.copy(config_path, run_dir / "config.toml")
    else:
        with open(run_dir / "config.json", "w") as f:
            json.dump(dataclasses.asdict(config), f, indent=2)

    import wandb
    if wandb.run is not None:
        wandb.finish()
