"""Hero Tool-Calling Accuracy Suite for TinyTools (RTX 4080, Polite Shared GPU).

Consolidates our best findings into a single unified Hero Model and evaluates two
targeted algorithmic upgrades on the exact Branch A + Real ASR apples-to-apples
INT4 scoreboard, writing exclusively to:
  - results/hero_tool_results.json
  - runs/hero_tool/

Runs:
  H1_8m_hero_stage2_mtp3_fp32      — 8M 4k Stage 2 (alpha=0.10, beta=0.05, Replay-Only KL)
                                     + Balanced Joint CAD/Noise/CopyAug/Multi-Arg + Joint MTP-3
  H1_8m_hero_ab_low_joint_mtp3_qad — Standard 5-ep hard STE Q4_0 QAD from H1 FP32 teacher
  H2_8m_hero_relaxqat_mtp3         — 2026 RelaxQAT-inspired continuous annealed QAD (8b->4b +
                                     cosine blend lambda: 0->1, locked exact Q4_0 final 25%)
                                     from the exact same H1 FP32 teacher
  H3_1m_ab_low_mtp3_fp32           — 1M 2k Stage 2 (alpha=0.10, beta=0.05, Replay-Only KL)
                                     + Joint MTP-3 (fixing the 1M capacity floor)
  H3_1m_ab_low_mtp3_qad            — 5-ep STE Q4_0 QAD polish on H3 1M FP32 teacher
  H4_8m_hero_lora64_fp32           — 8M 4k Merged LoRA r=64 + Balanced Joint CAD/Noise/CopyAug
                                     + light (alpha=0.10, beta=0.05) + Replay-Only KL
  H4_8m_hero_lora64_qad            — 5-ep STE Q4_0 QAD polish on H4 Merged LoRA r=64

Strict GPU Civility:
  - Acquires `gpu_guard.polite_gpu_slot(owner="tool-lead", min_free_mb=4096)` per run.
  - Calls `gpu_guard.check_yield_between_epochs(owner="tool-lead", min_free_mb=2048)` each epoch.
  - Keeps batch_size <= 32 and clears CUDA cache between runs.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import argparse
import gc
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import gpu_guard
from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import (
    apply_simulated_weight_quantization,
    evaluate_split,
    evaluate_tinystories_bpb,
    load_jsonl,
    load_trained_run,
)
from helpers.run_constrained_copy_study import evaluate_split_constrained, unseen_seen_metrics
from helpers.run_mtp_study import load_mtp_run
from mtp_model import MTPGPTNeo, generate_speculative_mtp, generate_standard_single
from prepare_data import perturb_asr_typo
from qat import disable_q4_qat, enable_q4_qat, qad_kl_loss
from run_bpb_preservation_study import (
    PackedLMDataset,
    apply_lora_to_gptneo,
    build_balanced_pruned_tokenizer_and_mapping,
    heal_pruned_model,
    load_tinystories_train_corpus,
    merge_and_unwrap_lora,
)
from tool_schema import (
    NO_TOOL_LABEL,
    format_prompt,
    format_target_compact,
    format_target_json,
)
from train_sft import (
    ToolSFTDataset,
    build_copy_augmentation_rows,
    evaluate_loss,
    make_collate_fn,
    set_seed,
)
from vocab_prune import (
    PrunedByteBPETokenizer,
    adapt_gptneo_vocab,
    compute_model_memory_stats,
    verify_tokenizer_roundtrip,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs" / "hero_tool"
RES_PATH = REPO_ROOT / "results" / "hero_tool_results.json"
OWNER = "tool-lead"


# ---------------------------------------------------------------------------
# Leak-free balanced joint augmentation recipe (strictly train.jsonl only)
# ---------------------------------------------------------------------------

NEG_PREFIXES = [
    "do not ",
    "don't ",
    "dont ",
    "please do not ",
    "please don't ",
    "stop, do not ",
    "hold off, don't ",
    "never ",
    "no need to ",
    "actually don't ",
]


def build_hero_joint_train_rows(
    base_train_rows: List[Dict],
    seed: int = 42,
    n_neg: int = 260,
    noise_frac: float = 0.25,
    n_copy_pos: int = 360,
    n_no_arg_anchor: int = 200,
    multi_arg_extra_copies: int = 1,
) -> List[Dict]:
    """Balanced, strictly leak-free joint augmentation from train.jsonl only.

    Fixes two failure modes identified in Branch A3 (`A3_8m_joint_mtp3_qad`):
      1. Over-abstention (false_abstention 18 vs 4): dials CAD negation to `n_neg=260`
         stratified evenly across all 10 negation prefixes instead of 400.
      2. Extra-arg hallucination on `no_arg` (extra_arg 44 vs 18): keeps slotted CopyAug
         moderate (`n_copy_pos=360`, +90 NO_TOOL nonce copies) and pairs it with clean
         `no_arg` anchor rows (+200) and targeted `multi_arg` upsampling (+1x train
         multi_arg = +179 rows) so slice proportions stay balanced.
    """
    rng = random.Random(seed + 777)
    rows = list(base_train_rows)

    # 1. Stratified CAD negation (strictly from positive train rows)
    pos_train = [r for r in base_train_rows if r["tool"] != NO_TOOL_LABEL]
    neg_sample = rng.sample(pos_train, min(n_neg, len(pos_train)))
    for idx, r in enumerate(neg_sample):
        pref = NEG_PREFIXES[idx % len(NEG_PREFIXES)]
        utt_neg = pref + r["utt"].strip().lower()
        rows.append({
            "id": f"hero_neg_{idx}",
            "split": "train",
            "utt": utt_neg,
            "tool": NO_TOOL_LABEL,
            "args": {},
            "orig_intent": "counterfactual_negation",
            "slice": "no_tool",
            "prompt": format_prompt(utt_neg),
            "target_json": format_target_json(NO_TOOL_LABEL, {}),
            "target_compact": format_target_compact(NO_TOOL_LABEL, {}),
        })

    # 2. ASR typo noise augmentation (proportional across train split)
    n_noise = int(round(noise_frac * len(base_train_rows)))
    for idx, r in enumerate(rng.sample(base_train_rows, min(n_noise, len(base_train_rows)))):
        noisy_utt = perturb_asr_typo(r["utt"], rng)
        ex = dict(r)
        ex["id"] = f"hero_asr_{idx}"
        ex["utt"] = noisy_utt
        ex["prompt"] = format_prompt(noisy_utt)
        rows.append(ex)

    # 3. Balanced open-vocab CopyAug (keep 4:1 pos:NO_TOOL nonce ratio, subsampled cleanly)
    full_copy = build_copy_augmentation_rows(base_train_rows, seed=seed)
    copy_pos = [r for r in full_copy if r["tool"] != NO_TOOL_LABEL]
    copy_neg = [r for r in full_copy if r["tool"] == NO_TOOL_LABEL]
    rng_c = random.Random(seed + 404)
    sel_pos = rng_c.sample(copy_pos, min(n_copy_pos, len(copy_pos)))
    n_copy_neg = min(int(round(len(sel_pos) * 0.25)), len(copy_neg))
    sel_neg = rng_c.sample(copy_neg, n_copy_neg)
    rows.extend(sel_pos)
    rows.extend(sel_neg)

    # 4. Clean `no_arg` anchor rows to prevent extra-arg drift from slotted CopyAug
    no_arg_train = [r for r in base_train_rows if r.get("slice") == "no_arg"]
    if n_no_arg_anchor > 0 and no_arg_train:
        anchor_sample = rng_c.sample(no_arg_train, min(n_no_arg_anchor, len(no_arg_train)))
        for idx, r in enumerate(anchor_sample):
            ex = dict(r)
            ex["id"] = f"hero_noarg_anchor_{idx}"
            rows.append(ex)

    # 5. Targeted `multi_arg` upsampling (strictly from train split)
    multi_arg_train = [r for r in base_train_rows if r.get("slice") == "multi_arg"]
    for rep in range(multi_arg_extra_copies):
        for idx, r in enumerate(multi_arg_train):
            ex = dict(r)
            ex["id"] = f"hero_multiarg_up_{rep}_{idx}"
            rows.append(ex)

    random.Random(seed + 2026).shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# RelaxQAT-Inspired Continuous Annealed Fake-Quantization (Local Only)
# ---------------------------------------------------------------------------


@dataclass
class RelaxQATState:
    """Shared schedule state for RelaxQAT continuous quantization relaxation."""

    lam: float = 0.0   # Blend weight: 0.0 = pure FP32, 1.0 = full quantized
    qmax: float = 127.0  # Symmetric max level: 127 (8b) -> 31 (6b) -> 7 (exact Q4_0)


def fake_quant_relaxed_ste(
    w: torch.Tensor,
    group_size: int = 64,
    qmax: float = 7.0,
    lam: float = 1.0,
) -> torch.Tensor:
    """RelaxQAT continuous symmetric group-64 fake quantization with STE.

    Forward value interpolates smoothly between FP32 `w` and symmetric `qmax`-level
    group-64 quantized `deq`:
        w_out = w + lam * (deq - w).detach()
    When `lam == 1.0` and `qmax == 7.0`, forward & backward are bit-identical to
    `qat.fake_quant_q4_0_ste` (exact hardware Q4_0).
    """
    if lam <= 0.0:
        return w
    orig_shape = w.shape
    w_f = w.float()
    flat = w_f.reshape(-1)
    pad_len = (group_size - (flat.numel() % group_size)) % group_size
    flat_p = F.pad(flat, (0, pad_len)) if pad_len > 0 else flat
    groups = flat_p.view(-1, group_size)
    with torch.no_grad():
        scale = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
        q = torch.clamp(torch.round(groups / scale), -qmax, qmax)
        deq = (q * scale).reshape(-1)[: flat.numel()].view(orig_shape)
    return (w_f + lam * (deq - w_f).detach()).to(w.dtype)


class RelaxQATLinear(nn.Module):
    def __init__(self, orig: nn.Linear, state: RelaxQATState, group_size: int = 64) -> None:
        super().__init__()
        self.orig = orig
        self.state = state
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_relaxed_ste(
            self.orig.weight,
            group_size=self.group_size,
            qmax=self.state.qmax,
            lam=self.state.lam,
        )
        return F.linear(x, w_q, self.orig.bias)


class RelaxQATEmbedding(nn.Module):
    def __init__(self, orig: nn.Embedding, state: RelaxQATState, group_size: int = 64) -> None:
        super().__init__()
        self.orig = orig
        self.state = state
        self.group_size = group_size

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_relaxed_ste(
            self.orig.weight,
            group_size=self.group_size,
            qmax=self.state.qmax,
            lam=self.state.lam,
        )
        return F.embedding(
            input_ids,
            w_q,
            padding_idx=self.orig.padding_idx,
            max_norm=self.orig.max_norm,
            norm_type=self.orig.norm_type,
            scale_grad_by_freq=self.orig.scale_grad_by_freq,
            sparse=self.orig.sparse,
        )


def enable_relax_qat(model: nn.Module, state: RelaxQATState, group_size: int = 64) -> int:
    n_wrapped = 0
    items: List[Tuple[nn.Module, str, nn.Module]] = []
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, (nn.Linear, nn.Embedding)) and not isinstance(
                child, (RelaxQATLinear, RelaxQATEmbedding)
            ):
                items.append((parent, name, child))
    for parent, name, child in items:
        if isinstance(child, nn.Linear):
            setattr(parent, name, RelaxQATLinear(child, state=state, group_size=group_size))
            n_wrapped += 1
        elif isinstance(child, nn.Embedding):
            setattr(parent, name, RelaxQATEmbedding(child, state=state, group_size=group_size))
            n_wrapped += 1
    return n_wrapped


def disable_relax_qat(model: nn.Module) -> int:
    n_unwrapped = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, (RelaxQATLinear, RelaxQATEmbedding)):
                setattr(parent, name, child.orig)
                n_unwrapped += 1
    return n_unwrapped


def relax_qat_schedule(progress: float) -> Tuple[float, float]:
    """Compute (lam, qmax) at normalized step progress in [0.0, 1.0].

    - Effective bitwidth anneals smoothly 8.0 -> 4.0 bits over p in [0.00, 0.60],
      locking at exact 4-bit (qmax = 7.0) for p >= 0.60 (epochs 4-5).
    - Blend factor `lam` cosine-ramps 0.0 -> 1.0 over p in [0.00, 0.75],
      locking at exact 1.0 (hard Q4_0) for p >= 0.75 (final 25% of training).
    """
    p = max(0.0, min(1.0, progress))
    # Bitwidth annealing: 8.0 -> 4.0 over first 60%
    b_prog = min(p / 0.60, 1.0)
    eff_bits = 8.0 - 4.0 * b_prog
    qmax = (2.0 ** (eff_bits - 1.0)) - 1.0
    if p >= 0.60:
        qmax = 7.0
    # Cosine relaxation ramp: 0.0 -> 1.0 over first 75%
    l_prog = min(p / 0.75, 1.0)
    lam = 0.5 * (1.0 - math.cos(math.pi * l_prog))
    if p >= 0.75:
        lam = 1.0
    return lam, qmax


# ---------------------------------------------------------------------------
# Healed Base Loader (Reuses existing cached bases cleanly, read-only!)
# ---------------------------------------------------------------------------


def load_or_build_healed_base(
    model_name: str,
    target_vocab: int,
    base_train_rows: List[Dict],
    ts_train: Sequence[str],
    ts_dev: Sequence[str],
    special_tokens: List[str],
    device: torch.device,
    smoke: bool = False,
) -> Tuple[Dict[str, torch.Tensor], PrunedByteBPETokenizer, int]:
    tag = f"{model_name.split('-')[-1].lower()}_v{target_vocab}"

    # 1. Reuse existing 8M 4k healed base from runs/bpb_study (read-only)
    if tag == "8m_v4096":
        bpb_tok = REPO_ROOT / "runs" / "bpb_study" / "balanced_v4096_tokenizer.json"
        bpb_pt = REPO_ROOT / "runs" / "bpb_study" / "base_4k_bal_healed.pt"
        if bpb_tok.exists() and bpb_pt.exists():
            tok = PrunedByteBPETokenizer.load(bpb_tok)
            sd = torch.load(bpb_pt, map_location="cpu", weights_only=True)
            return sd, tok, tok.vocab_size - len(special_tokens)

    # 2. Reuse existing Branch A healed base if present (read-only)
    ba_dir = REPO_ROOT / "runs" / "branch_a" / "_healed_bases" / tag
    if (ba_dir / "tokenizer.json").exists() and (ba_dir / "healed_base.pt").exists():
        tok = PrunedByteBPETokenizer.load(ba_dir / "tokenizer.json")
        sd = torch.load(ba_dir / "healed_base.pt", map_location="cpu", weights_only=True)
        return sd, tok, tok.vocab_size - len(special_tokens)

    # 3. Fallback: build and cache under runs/hero_tool/_healed_bases/
    cache_dir = RUNS_DIR / "_healed_bases" / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    pt_path = cache_dir / "healed_base.pt"
    if tok_path.exists() and pt_path.exists() and not smoke:
        tok = PrunedByteBPETokenizer.load(tok_path)
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
        return sd, tok, tok.vocab_size - len(special_tokens)

    massive_texts = [r["prompt"] + r["target_compact"] for r in base_train_rows]
    tok, old2new, sp_init = build_balanced_pruned_tokenizer_and_mapping(
        base_model_name=model_name,
        massive_texts=massive_texts,
        general_texts=ts_train,
        target_base_vocab=target_vocab,
        special_tokens=special_tokens,
    )
    verify_tokenizer_roundtrip(tok, massive_texts[:200])
    tok.save(tok_path)

    raw_base = AutoModelForCausalLM.from_pretrained(model_name)
    adapted = adapt_gptneo_vocab(raw_base, tok, old2new, sp_init).to(device)
    base_v = tok.vocab_size - len(special_tokens)
    healed, _ = heal_pruned_model(
        model=adapted,
        tokenizer=tok,
        train_stories=ts_train[: (300 if smoke else len(ts_train))],
        dev_stories=ts_dev[: (60 if smoke else len(ts_dev))],
        base_vocab_size=base_v,
        device=device,
        epochs=1 if smoke else 3,
        batch_size=32,
        seq_len=256,
        lr=4e-4,
    )
    sd = {k: v.detach().cpu().clone() for k, v in healed.state_dict().items()}
    if not smoke:
        torch.save(sd, pt_path)
    del healed, adapted, raw_base
    gc.collect()
    torch.cuda.empty_cache()
    return sd, tok, base_v


def _build_gptneo_from_sd(
    model_name: str,
    tok: PrunedByteBPETokenizer,
    sd: Dict[str, torch.Tensor],
) -> nn.Module:
    m = AutoModelForCausalLM.from_pretrained(model_name)
    d = m.transformer.wte.weight.shape[1]
    m.transformer.wte = nn.Embedding(tok.vocab_size, d)
    m.lm_head = nn.Linear(d, tok.vocab_size, bias=False)
    m.config.vocab_size = tok.vocab_size
    m.config.eos_token_id = tok.eos_token_id
    m.config.pad_token_id = tok.pad_token_id
    m.tie_weights()
    m.load_state_dict(sd)
    return m


# ---------------------------------------------------------------------------
# Stage 2 Trainer (with Polite GPU Yield Between Epochs)
# ---------------------------------------------------------------------------


def train_hero_stage2(
    run_id: str,
    model_name: str,
    target_vocab: int,
    healed_sd: Dict[str, torch.Tensor],
    tokenizer: PrunedByteBPETokenizer,
    base_vocab_size: int,
    train_rows: List[Dict],
    val_rows: List[Dict],
    ts_train: Sequence[str],
    device: torch.device,
    seed: int = 42,
    epochs: int = 16,
    lr: float = 3e-4,
    batch_size: int = 32,
    replay_weight: float = 0.10,
    kl_weight: float = 0.05,
    replay_only_kl: bool = True,
    with_mtp3: bool = True,
    mtp_loss_weight: float = 0.30,
    lora_r: int = 0,
    extra_meta: Optional[Dict] = None,
    smoke: bool = False,
) -> Tuple[nn.Module, Dict]:
    out_dir = RUNS_DIR / run_id
    if (out_dir / "best_model.pt").exists() and (out_dir / "train_config.json").exists() and not smoke:
        print(f"  [Cache Hit] {run_id}", flush=True)
        cfg = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8"))
        if cfg.get("arch") == "gptneo_mtp":
            mdl, _, _ = load_mtp_run(out_dir, device)
        else:
            mdl, _, _ = load_trained_run(out_dir, device)
        return mdl, cfg

    set_seed(seed)
    if not smoke:
        out_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save(out_dir / "tokenizer.json")
    if smoke:
        epochs = 1
        train_rows = train_rows[:128]

    backbone = _build_gptneo_from_sd(model_name, tokenizer, healed_sd).to(device)
    ref_model = _build_gptneo_from_sd(model_name, tokenizer, healed_sd).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    hooks = []
    if lora_r > 0:
        assert not with_mtp3, "LoRA run uses backbone-only"
        apply_lora_to_gptneo(backbone, r=lora_r, alpha=float(lora_r * 2))
        sp_mask = torch.zeros((tokenizer.vocab_size, 1), device=device)
        sp_mask[base_vocab_size:] = 1.0
        hooks.append(backbone.transformer.wte.weight.register_hook(lambda g: g * sp_mask.to(g.dtype)))
        decay, nodecay = [], []
        for n, p in backbone.named_parameters():
            if not p.requires_grad:
                continue
            (nodecay if ("wte" in n or "ln_f" in n or p.ndim < 2) else decay).append(p)
        model: nn.Module = backbone
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}],
            lr=lr,
        )
    elif with_mtp3:
        model = MTPGPTNeo(
            backbone=backbone,
            num_mtp_heads=3,
            mtp_loss_weight=mtp_loss_weight,
            hidden_mult=1,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        model = backbone
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    train_ds = ToolSFTDataset(train_rows, tokenizer, "compact", max_len=384)
    val_ds = ToolSFTDataset(val_rows[: (64 if smoke else len(val_rows))], tokenizer, "compact", max_len=384)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    replay_ds = PackedLMDataset(ts_train[: (300 if smoke else len(ts_train))], tokenizer, seq_len=128)
    replay_loader = DataLoader(replay_ds, batch_size=16, shuffle=True, drop_last=True)
    replay_iter = iter(replay_loader)

    total_steps = max(len(train_loader) * epochs, 1)
    warmup = max(int(total_steps * 0.08), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val = float("inf")
    best_sd = None
    t0 = time.time()
    print(
        f"\n=== Training {run_id} (rows={len(train_rows)}, ep={epochs}, lr={lr}, "
        f"a={replay_weight}, b={kl_weight}, mtp={with_mtp3}, lora={lora_r}) ===",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        tot_tool = 0.0
        n_st = 0
        for batch in train_loader:
            ii = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            lb = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if with_mtp3:
                    out_t = model(input_ids=ii, attention_mask=am, labels=lb)
                    loss = out_t["loss"]
                    tool_logits = out_t["logits"]
                    tool_ce_val = float(out_t["ce_loss"].item())
                    bb = model.backbone
                else:
                    out_t = model(input_ids=ii, attention_mask=am, labels=lb)
                    loss = out_t.loss
                    tool_logits = out_t.logits
                    tool_ce_val = float(out_t.loss.item())
                    bb = model

                try:
                    rep_ids = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    rep_ids = next(replay_iter)
                rep_ids = rep_ids.to(device)
                out_rep = bb(input_ids=rep_ids, labels=rep_ids)

                if replay_weight > 0.0:
                    loss = loss + replay_weight * out_rep.loss

                if kl_weight > 0.0:
                    with torch.no_grad():
                        ref_l = ref_model(input_ids=rep_ids).logits[:, :-1, :].float()
                        ref_p = F.softmax(ref_l, dim=-1)
                        ref_lp = F.log_softmax(ref_l, dim=-1)
                    cur_lp = F.log_softmax(out_rep.logits[:, :-1, :].float(), dim=-1)
                    kl_rep = (ref_p * (ref_lp - cur_lp)).sum(dim=-1).mean()

                    if not replay_only_kl:
                        pmask = (lb[:, 1:] == -100) & (am[:, 1:] == 1)
                        if pmask.any():
                            with torch.no_grad():
                                rp_l = ref_model(input_ids=ii, attention_mask=am).logits[:, :-1, :].float()
                                rp_p = F.softmax(rp_l, dim=-1)
                                rp_lp = F.log_softmax(rp_l, dim=-1)
                            cp_lp = F.log_softmax(tool_logits[:, :-1, :].float(), dim=-1)
                            kl_p = (rp_p * (rp_lp - cp_lp)).sum(dim=-1)[pmask].mean()
                            kl_loss = 0.7 * kl_rep + 0.3 * kl_p
                        else:
                            kl_loss = kl_rep
                    else:
                        kl_loss = kl_rep
                    loss = loss + kl_weight * kl_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_tool += tool_ce_val
            n_st += 1

        bb_eval = model.backbone if with_mtp3 else model
        v_ce = evaluate_loss(bb_eval, val_loader, device, is_hnet=False)["val_ce"]
        if v_ce < best_val:
            best_val = v_ce
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs) or ep % 4 == 0:
            print(
                f"  [{run_id}] ep {ep:2d}/{epochs} | tool_ce={tot_tool/max(n_st,1):.4f} "
                f"| val_ce={v_ce:.4f} | {time.time()-t0:.1f}s",
                flush=True,
            )
        gpu_guard.check_yield_between_epochs(owner=OWNER, min_free_mb=2048)

    for h in hooks:
        h.remove()
    del ref_model

    assert best_sd is not None
    model.load_state_dict(best_sd)
    if lora_r > 0:
        model = merge_and_unwrap_lora(model)
    model.to(device).eval()

    mem = compute_model_memory_stats(model)
    cfg = {
        "run_id": run_id,
        "model_name": model_name,
        "fmt": "compact",
        "arch": "gptneo_mtp" if with_mtp3 else "gptneo",
        "vocab_size_requested": target_vocab,
        "vocab_size_actual": tokenizer.vocab_size,
        "num_mtp_heads": 3 if with_mtp3 else 0,
        "mtp_loss_weight": mtp_loss_weight if with_mtp3 else 0.0,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "replay_weight": replay_weight,
        "kl_weight": kl_weight,
        "replay_only_kl": replay_only_kl,
        "lora_r": lora_r,
        "train_rows_count": len(train_rows),
        "best_val_ce": round(best_val, 5),
        "train_time_s": round(time.time() - t0, 1),
        "memory": mem,
    }
    if extra_meta:
        cfg.update(extra_meta)
    if not smoke:
        torch.save(model.state_dict(), out_dir / "best_model.pt")
        (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return model, cfg


# ---------------------------------------------------------------------------
# QAD Polish Trainer (Supports both Hard STE Q4_0 and RelaxQAT Annealed QAD)
# ---------------------------------------------------------------------------


class MaskedQADDataset(Dataset):
    """Tool SFT dataset carrying a per-row boolean flag for teacher-KL masking."""

    def __init__(self, rows: List[Dict], tokenizer: PrunedByteBPETokenizer, max_len: int = 384) -> None:
        self.samples: List[Tuple[List[int], List[int], bool]] = []
        for row in rows:
            prompt_ids = tokenizer.encode(row["prompt"], add_eos=False)
            target_ids = tokenizer.encode(row["target_compact"], add_eos=True)
            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            if len(input_ids) > max_len:
                overflow = len(input_ids) - max_len
                input_ids = input_ids[overflow:]
                labels = labels[overflow:]
            rid = str(row.get("id", ""))
            # Teacher was trained on clean rows; mask teacher KL on CAD negation, synthetic copy, & typo rows
            use_kl = not (
                row.get("orig_intent") == "counterfactual_negation"
                or rid.startswith("hero_neg_")
                or rid.startswith("hero_asr_")
                or rid.startswith("aug_copy_")
            )
            self.samples.append((input_ids, labels, use_kl))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int], bool]:
        return self.samples[idx]


def make_masked_qad_collate_fn(pad_id: int):
    def collate(batch: List[Tuple[List[int], List[int], bool]]) -> Dict[str, torch.Tensor]:
        max_t = max(len(x[0]) for x in batch)
        B = len(batch)
        input_ids = torch.full((B, max_t), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_t), dtype=torch.long)
        labels = torch.full((B, max_t), -100, dtype=torch.long)
        use_kl = torch.zeros((B,), dtype=torch.bool)
        for i, (ids, lbls, kl_ok) in enumerate(batch):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lbls, dtype=torch.long)
            use_kl[i] = kl_ok
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "use_kl": use_kl,
        }

    return collate


def train_hero_qad(
    run_id: str,
    teacher_run_dir: Path,
    train_rows: List[Dict],
    val_rows: List[Dict],
    ts_train: Sequence[str],
    device: torch.device,
    mode: str = "ste",  # "ste" or "relaxqat"
    epochs: int = 5,
    lr: float = 1e-4,
    batch_size: int = 32,
    replay_weight: float = 0.15,
    rep_kl_weight: float = 0.25,
    tool_kl_weight: float = 0.50,
    mask_synthetic_teacher_kl: bool = False,
    seed: int = 42,
    smoke: bool = False,
    smoke_teacher_model: Optional[nn.Module] = None,
    smoke_teacher_tok: Optional[PrunedByteBPETokenizer] = None,
    smoke_teacher_cfg: Optional[Dict] = None,
) -> Tuple[nn.Module, PrunedByteBPETokenizer, Dict]:
    """5-epoch Quantization-Aware Distillation (hard STE Q4_0 vs RelaxQAT annealed)."""
    assert mode in ("ste", "relaxqat")
    out_dir = RUNS_DIR / run_id

    if not smoke and (out_dir / "best_model.pt").exists() and (out_dir / "train_config.json").exists():
        print(f"  [Cache Hit] {run_id}", flush=True)
        cfg = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8"))
        if cfg.get("arch") == "gptneo_mtp":
            m, tk, _ = load_mtp_run(out_dir, device)
        else:
            m, tk, _ = load_trained_run(out_dir, device)
        return m, tk, cfg

    set_seed(seed)
    if smoke:
        assert smoke_teacher_model is not None and smoke_teacher_tok is not None and smoke_teacher_cfg is not None
        t_cfg = dict(smoke_teacher_cfg)
        is_mtp = t_cfg.get("arch") == "gptneo_mtp"
        tok = smoke_teacher_tok
        teacher = smoke_teacher_model.to(device)
        # Clone teacher weights into a fresh student module
        bb_clone = _build_gptneo_from_sd(
            t_cfg["model_name"],
            tok,
            {k: v.detach().cpu().clone() for k, v in (teacher.backbone if is_mtp else teacher).state_dict().items()},
        )
        if is_mtp:
            student: nn.Module = MTPGPTNeo(
                backbone=bb_clone,
                num_mtp_heads=int(t_cfg.get("num_mtp_heads", 3)),
                mtp_loss_weight=float(t_cfg.get("mtp_loss_weight", 0.30)),
                hidden_mult=1,
            ).to(device)
            student.load_state_dict({k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()})
        else:
            student = bb_clone.to(device)
        epochs = 1
        train_rows = train_rows[:128]
    else:
        t_cfg = json.loads((teacher_run_dir / "train_config.json").read_text(encoding="utf-8"))
        is_mtp = t_cfg.get("arch") == "gptneo_mtp"
        out_dir.mkdir(parents=True, exist_ok=True)
        if is_mtp:
            teacher, tok, _ = load_mtp_run(teacher_run_dir, device)
            student, _, _ = load_mtp_run(teacher_run_dir, device)
        else:
            teacher, tok, _ = load_trained_run(teacher_run_dir, device)
            student, _, _ = load_trained_run(teacher_run_dir, device)
        tok.save(out_dir / "tokenizer.json")

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    relax_state = RelaxQATState(lam=0.0, qmax=127.0)
    if mode == "ste":
        n_wrap = enable_q4_qat(student, group_size=64)
    else:
        n_wrap = enable_relax_qat(student, state=relax_state, group_size=64)

    print(
        f"\n=== QAD Polish ({mode.upper()}): {run_id} "
        f"(wrapped {n_wrap} modules, ep={epochs}, lr={lr}, rep_w={replay_weight}, rep_kl={rep_kl_weight}) ===",
        flush=True,
    )

    shuffled_rows = list(train_rows)
    random.Random(seed + 999).shuffle(shuffled_rows)
    val_ds = ToolSFTDataset(val_rows[: (64 if smoke else len(val_rows))], tok, "compact", max_len=384)
    val_collate_fn = make_collate_fn(tok.pad_token_id)
    if mask_synthetic_teacher_kl:
        train_ds: Dataset = MaskedQADDataset(shuffled_rows, tok, max_len=384)
        train_collate_fn = make_masked_qad_collate_fn(tok.pad_token_id)
    else:
        train_ds = ToolSFTDataset(shuffled_rows, tok, "compact", max_len=384)
        train_collate_fn = val_collate_fn
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=train_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=val_collate_fn)

    replay_ds = PackedLMDataset(ts_train[: (300 if smoke else len(ts_train))], tok, seq_len=128)
    replay_loader = DataLoader(replay_ds, batch_size=16, shuffle=True, drop_last=True)
    replay_iter = iter(replay_loader)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(len(train_loader) * epochs, 1)
    eta_min = lr * (0.15 if mode == "relaxqat" else 0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=eta_min)

    best_val = float("inf")
    best_sd = None
    global_step = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        for batch in train_loader:
            if mode == "relaxqat":
                prog = float(global_step) / float(max(total_steps - 1, 1))
                relax_state.lam, relax_state.qmax = relax_qat_schedule(prog)

            ii = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            lb = batch["labels"].to(device)
            opt.zero_grad(set_to_none=True)

            if is_mtp:
                out_s = student(input_ids=ii, attention_mask=am, labels=lb)
                loss = out_s["loss"]
                s_logits = out_s["logits"]
                s_bb = student.backbone
                t_bb = teacher.backbone
            else:
                out_s = student(input_ids=ii, attention_mask=am, labels=lb)
                loss = out_s.loss
                s_logits = out_s.logits
                s_bb = student
                t_bb = teacher

            # Soft-logit QAD on tool target tokens from FP32 teacher
            t_mask = lb[:, 1:] != -100
            if mask_synthetic_teacher_kl and "use_kl" in batch:
                kl_rows = batch["use_kl"].to(device).unsqueeze(1)
                t_mask = t_mask & kl_rows
            with torch.no_grad():
                t_logits = t_bb(input_ids=ii, attention_mask=am).logits
            loss = loss + tool_kl_weight * qad_kl_loss(
                s_logits[:, :-1, :], t_logits[:, :-1, :], t_mask, temperature=2.0
            )

            # Replay + soft-logit QAD on general English (keeps INT4 BPB low!)
            try:
                rep_ids = next(replay_iter)
            except StopIteration:
                replay_iter = iter(replay_loader)
                rep_ids = next(replay_iter)
            rep_ids = rep_ids.to(device)
            out_rep = s_bb(input_ids=rep_ids, labels=rep_ids)
            with torch.no_grad():
                t_rep_l = t_bb(input_ids=rep_ids).logits
            rep_mask = torch.ones_like(rep_ids[:, 1:], dtype=torch.bool)
            loss = loss + replay_weight * out_rep.loss + rep_kl_weight * qad_kl_loss(
                out_rep.logits[:, :-1, :], t_rep_l[:, :-1, :], rep_mask, temperature=2.0
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

        # ALWAYS evaluate val_ce under EXACT hard Q4_0 (lam=1.0, qmax=7.0)
        saved_lam, saved_qmax = relax_state.lam, relax_state.qmax
        if mode == "relaxqat":
            relax_state.lam = 1.0
            relax_state.qmax = 7.0
        bb_eval = student.backbone if is_mtp else student
        v_ce = evaluate_loss(bb_eval, val_loader, device, is_hnet=False)["val_ce"]
        if v_ce < best_val:
            best_val = v_ce
            if mode == "ste":
                disable_q4_qat(student)
                best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                enable_q4_qat(student, group_size=64)
            else:
                disable_relax_qat(student)
                best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                enable_relax_qat(student, state=relax_state, group_size=64)
        if mode == "relaxqat":
            print(
                f"  [{run_id}] RelaxQAT ep {ep}/{epochs} | end(lam={saved_lam:.2f}, qmax={saved_qmax:.1f}) "
                f"| exact-Q4 val_ce={v_ce:.4f} | {time.time()-t0:.1f}s",
                flush=True,
            )
            relax_state.lam, relax_state.qmax = saved_lam, saved_qmax
        else:
            print(
                f"  [{run_id}] STE-QAD ep {ep}/{epochs} | exact-Q4 val_ce={v_ce:.4f} | {time.time()-t0:.1f}s",
                flush=True,
            )
        gpu_guard.check_yield_between_epochs(owner=OWNER, min_free_mb=2048)

    if mode == "ste":
        disable_q4_qat(student)
    else:
        disable_relax_qat(student)
    if not smoke:
        del teacher
    assert best_sd is not None
    student.load_state_dict(best_sd)
    student.to(device).eval()

    mem = compute_model_memory_stats(student)
    cfg = dict(t_cfg)
    cfg.update({
        "run_id": run_id,
        "teacher_run": teacher_run_dir.name,
        "qad_mode": mode,
        "qad_epochs": epochs,
        "qad_lr": lr,
        "qad_replay_weight": replay_weight,
        "qad_rep_kl_weight": rep_kl_weight,
        "qad_tool_kl_weight": tool_kl_weight,
        "best_val_ce": round(best_val, 5),
        "train_time_s": round(time.time() - t0, 1),
        "memory": mem,
    })
    if not smoke:
        torch.save(student.state_dict(), out_dir / "best_model.pt")
        (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return student, tok, cfg


# ---------------------------------------------------------------------------
# Full Apples-to-Apples INT4 Evaluation (Branch A + Real ASR Clean & Noisy)
# ---------------------------------------------------------------------------


def evaluate_hero_run(
    run_id: str,
    branch: str,
    scale: str,
    desc: str,
    model: nn.Module,
    tok: PrunedByteBPETokenizer,
    cfg: Dict,
    test_clean: List[Dict],
    test_asr: List[Dict],
    real_asr_clean: Optional[List[Dict]],
    real_asr_noisy: Optional[List[Dict]],
    clinc_rows: List[Dict],
    curated_rows: List[Dict],
    unseen_ids: Set[str],
    seen_slot_ids: Set[str],
    device: torch.device,
    smoke: bool = False,
) -> Dict:
    is_mtp = cfg.get("arch") == "gptneo_mtp"
    bb_fp32 = model.backbone if is_mtp else model
    mem = compute_model_memory_stats(model)

    ts_val_cache = DATA_DIR / "tinystories_val120.jsonl"
    bpb_fp32 = evaluate_tinystories_bpb(bb_fp32, tok, is_hnet=False, device=device, cache_path=ts_val_cache)
    q_full = apply_simulated_weight_quantization(model, "int4").to(device)
    q_full.eval()
    q_bb = q_full.backbone if is_mtp else q_full
    bpb_int4 = evaluate_tinystories_bpb(q_bb, tok, is_hnet=False, device=device, cache_path=ts_val_cache)

    tc = test_clean[:24] if smoke else test_clean
    ta = test_asr[:24] if smoke else test_asr
    cl = clinc_rows[:24] if smoke else clinc_rows
    ch = curated_rows[:16] if smoke else curated_rows

    cln_u, _ = evaluate_split(q_bb, tok, tc, "compact", False, device, batch_size=32)
    cln_t, cln_t_preds = evaluate_split_constrained(q_bb, tok, tc, False, device, batch_size=32)
    asr_t, _ = evaluate_split_constrained(q_bb, tok, ta, False, device, batch_size=32)
    clinc_t, _ = evaluate_split_constrained(q_bb, tok, cl, False, device, batch_size=32)
    chal_t, _ = evaluate_split_constrained(q_bb, tok, ch, False, device, batch_size=32)
    ss_t = unseen_seen_metrics(cln_t_preds, unseen_ids, seen_slot_ids)

    real_asr_clean_em = None
    real_asr_clean_tool = None
    real_asr_noisy_em = None
    real_asr_noisy_tool = None
    if real_asr_clean is not None:
        rc = real_asr_clean[:24] if smoke else real_asr_clean
        rc_res, _ = evaluate_split_constrained(q_bb, tok, rc, False, device, batch_size=32)
        real_asr_clean_em = rc_res["overall"]["exact_match"]
        real_asr_clean_tool = rc_res["overall"]["tool_acc"]
    if real_asr_noisy is not None:
        rn = real_asr_noisy[:24] if smoke else real_asr_noisy
        rn_res, _ = evaluate_split_constrained(q_bb, tok, rn, False, device, batch_size=32)
        real_asr_noisy_em = rn_res["overall"]["exact_match"]
        real_asr_noisy_tool = rn_res["overall"]["tool_acc"]

    mtp_pass_sp = None
    mtp_dec_sp = None
    bit_exact = None
    if is_mtp:
        n_ok = 0
        tot_toks = 0
        tot_passes = 0
        tot_ver = 0
        for r in tc:
            std_ids, _ = generate_standard_single(q_bb, tok, r, max_new_tokens=40, device=device, use_trie=True)
            st = generate_speculative_mtp(q_full, tok, r, max_new_tokens=40, device=device, use_trie=True)
            if st.gen_ids == std_ids:
                n_ok += 1
            tot_toks += len(st.gen_ids)
            tot_passes += st.total_main_passes
            tot_ver += st.verify_passes
        bit_exact = f"{n_ok}/{len(tc)}"
        mtp_pass_sp = round(tot_toks / max(tot_passes, 1), 3)
        mtp_dec_sp = round(max(tot_toks - len(tc), 1) / max(tot_ver, 1), 3)
        assert n_ok == len(tc), f"MTP-3 bit-exact check FAILED for {run_id}: {bit_exact}"

    del q_full
    gc.collect()
    torch.cuda.empty_cache()

    rec = {
        "id": run_id,
        "branch": branch,
        "scale": scale,
        "description": desc,
        "params_m": round(mem["total_params"] / 1e6, 2),
        "int4_mb": mem["int4_mb"],
        "clean_em_free": cln_u["overall"]["exact_match"],
        "clean_em_trie": cln_t["overall"]["exact_match"],
        "tool_acc": cln_t["overall"]["tool_acc"],
        "multi_arg_em": cln_t["by_slice"].get("multi_arg", {}).get("exact_match"),
        "by_slice_free": cln_u["by_slice"],
        "by_slice_trie": cln_t["by_slice"],
        "error_taxonomy_trie": cln_t.get("error_taxonomy"),
        "m_un72_trie": ss_t["unseen_em"],
        "c_un12_trie": chal_t["by_slice"].get("unseen_entities", {}).get("exact_match"),
        "synth_noise_em": asr_t["overall"]["exact_match"],
        "real_asr_clean_em": real_asr_clean_em,
        "real_asr_clean_tool": real_asr_clean_tool,
        "real_asr_noisy_em": real_asr_noisy_em,
        "real_asr_noisy_tool": real_asr_noisy_tool,
        "negation_12": chal_t["by_slice"].get("negation_cancel", {}).get("exact_match"),
        "clinc_oos": clinc_t["overall"]["exact_match"],
        "bpb_fp32": round(bpb_fp32["tinystories_bpb"], 3),
        "bpb_int4": round(bpb_int4["tinystories_bpb"], 3),
        "mtp_pass_speedup": mtp_pass_sp,
        "mtp_decode_speedup": mtp_dec_sp,
        "bit_exact": bit_exact,
        "train_config": {
            k: cfg.get(k)
            for k in (
                "epochs",
                "lr",
                "replay_weight",
                "kl_weight",
                "replay_only_kl",
                "lora_r",
                "qad_mode",
                "qad_epochs",
                "qad_lr",
                "train_rows_count",
                "best_val_ce",
                "train_time_s",
            )
            if k in cfg
        },
        "status": "CANDIDATE",
    }
    rasr_str = (
        f"RealASR={real_asr_clean_em:.1f}/{real_asr_noisy_em:.1f}%"
        if (real_asr_clean_em is not None and real_asr_noisy_em is not None)
        else "RealASR=N/A"
    )
    print(
        f"  [Eval] {run_id:34s} | {rec['int4_mb']:.2f}MB | ClnT={rec['clean_em_trie']:.1f}% "
        f"(Free={rec['clean_em_free']:.1f}%) | Tool={rec['tool_acc']:.1f}% | MArg={rec['multi_arg_em']}% | "
        f"Un72={rec['m_un72_trie']:.1f}% | Noise={rec['synth_noise_em']:.1f}% | {rasr_str} | "
        f"Neg={rec['negation_12']}% | OOS={rec['clinc_oos']:.1f}% | BPB4={rec['bpb_int4']:.2f} | "
        f"MTP={mtp_dec_sp} ({bit_exact})",
        flush=True,
    )
    return rec


def _save_results(results: Dict[str, Dict]) -> None:
    RES_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "owner": OWNER,
        "runs": results,
    }
    RES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="TinyTools Hero Tool-Calling Accuracy Suite")
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of groups/runs to execute: H1, H2, H3, H4 or exact run_ids",
    )
    ap.add_argument("--force", action="store_true", help="Re-evaluate even if run_id is already in results JSON")
    ap.add_argument("--smoke", action="store_true", help="1-epoch tiny sanity check (does not overwrite results JSON)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict] = {}
    if RES_PATH.exists() and not args.smoke:
        results = json.loads(RES_PATH.read_text(encoding="utf-8")).get("runs", {})

    # Load all datasets on CPU before acquiring any GPU slot
    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    test_clean = load_jsonl(DATA_DIR / "test_clean.jsonl")
    test_asr = load_jsonl(DATA_DIR / "test_asr_typo.jsonl")
    real_asr_clean_p = DATA_DIR / "test_real_asr_clean.jsonl"
    real_asr_noisy_p = DATA_DIR / "test_real_asr_noisy.jsonl"
    real_asr_clean = load_jsonl(real_asr_clean_p) if real_asr_clean_p.exists() else None
    real_asr_noisy = load_jsonl(real_asr_noisy_p) if real_asr_noisy_p.exists() else None
    meta = json.loads((DATA_DIR / "schema_meta.json").read_text(encoding="utf-8"))
    special_tokens = list(meta["special_tokens"])
    clinc_rows = load_clinc_oos(500)
    curated_rows = build_curated_rows()

    train_slot_vals = {v.strip().lower() for r in train_rows for v in r["args"].values()}
    unseen_ids = {
        r["id"]
        for r in test_clean
        if r["args"] and any(v.strip().lower() not in train_slot_vals for v in r["args"].values())
    }
    seen_slot_ids = {r["id"] for r in test_clean if r["args"] and r["id"] not in unseen_ids}

    ts_train, ts_dev = load_tinystories_train_corpus(
        val_cache_path=DATA_DIR / "tinystories_val120.jsonl",
        train_cache_path=DATA_DIR / "tinystories_train_4000.jsonl",
    )

    hero_joint_rows = build_hero_joint_train_rows(
        base_train_rows=train_rows,
        seed=42,
        n_neg=260,
        noise_frac=0.25,
        n_copy_pos=360,
        n_no_arg_anchor=200,
        multi_arg_extra_copies=1,
    )
    # V2 lean-clean joint recipe: removes heavy synthetic typo dilution & preserves prompt-KL
    hero_v2_s2_rows = build_hero_joint_train_rows(
        base_train_rows=train_rows,
        seed=42,
        n_neg=220,
        noise_frac=0.10,
        n_copy_pos=180,
        n_no_arg_anchor=100,
        multi_arg_extra_copies=1,
    )
    hero_v2_qad_rows = build_hero_joint_train_rows(
        base_train_rows=train_rows,
        seed=42,
        n_neg=220,
        noise_frac=0.0,
        n_copy_pos=180,
        n_no_arg_anchor=100,
        multi_arg_extra_copies=1,
    )
    print(
        f"[HeroData] base_train={len(train_rows)}, hero_joint={len(hero_joint_rows)}, "
        f"hero_v2_s2={len(hero_v2_s2_rows)}, hero_v2_qad={len(hero_v2_qad_rows)}, "
        f"real_asr_clean={len(real_asr_clean) if real_asr_clean else 0}, "
        f"real_asr_noisy={len(real_asr_noisy) if real_asr_noisy else 0}",
        flush=True,
    )

    def want(tag: str, run_id: str) -> bool:
        if not args.only:
            return True
        return (tag in args.only) or (run_id in args.only)

    def should_skip(run_id: str) -> bool:
        if args.smoke or args.force:
            return False
        if run_id in results:
            print(f"  [Already Evaluated] {run_id}", flush=True)
            return True
        return False

    # Keep smoke teachers in memory across H1->H2 when --smoke is used
    smoke_cache: Dict[str, Tuple[nn.Module, PrunedByteBPETokenizer, Dict]] = {}

    # ------------------------------------------------------------------
    # H1 Teacher: 8M Hero Stage 2 (alpha=0.10, beta=0.05) + Joint + MTP-3
    # ------------------------------------------------------------------
    h1_fp32_id = "H1_8m_hero_stage2_mtp3_fp32"
    need_h1_teacher = (
        want("H1", h1_fp32_id)
        or want("H1", "H1_8m_hero_ab_low_joint_mtp3_qad")
        or want("H2", "H2_8m_hero_relaxqat_mtp3")
    )
    if need_h1_teacher and (not should_skip(h1_fp32_id) or (not (RUNS_DIR / h1_fp32_id / "best_model.pt").exists())):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sd8, tok8, base_v8 = load_or_build_healed_base(
                "roneneldan/TinyStories-8M", 4096, train_rows, ts_train, ts_dev, special_tokens, device, smoke=args.smoke
            )
            mdl, cfg = train_hero_stage2(
                run_id=h1_fp32_id,
                model_name="roneneldan/TinyStories-8M",
                target_vocab=4096,
                healed_sd=sd8,
                tokenizer=tok8,
                base_vocab_size=base_v8,
                train_rows=hero_joint_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                seed=42,
                epochs=16,
                lr=3e-4,
                batch_size=32,
                replay_weight=0.10,
                kl_weight=0.05,
                replay_only_kl=True,
                with_mtp3=True,
                mtp_loss_weight=0.30,
                lora_r=0,
                extra_meta={"recipe": "hero_joint_n260_noise25_copy360_noarg200_marg2x"},
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h1_fp32_id,
                "Hero-Unified",
                "8M",
                "8M 4k Stage 2 (a=0.10, b=0.05, Rep-KL) + Balanced Joint + MTP-3 (INT4 PTQ)",
                mdl,
                tok8,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke:
                smoke_cache[h1_fp32_id] = (mdl.cpu(), tok8, cfg)
            else:
                del mdl
                results[h1_fp32_id] = rec
                _save_results(results)
            gc.collect()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # H1 QAD: Standard 5-epoch STE Q4_0 QAD on H1 Teacher
    # ------------------------------------------------------------------
    h1_qad_id = "H1_8m_hero_ab_low_joint_mtp3_qad"
    if want("H1", h1_qad_id) and not should_skip(h1_qad_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h1_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h1_qad_id,
                teacher_run_dir=RUNS_DIR / h1_fp32_id,
                train_rows=hero_joint_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="ste",
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.15,
                rep_kl_weight=0.25,
                tool_kl_weight=0.50,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h1_qad_id,
                "Hero-Unified",
                "8M",
                "8M Unified Hero: (a=0.10, b=0.05) + Balanced Joint + MTP-3 + 5-ep STE Q4_0 QAD",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke and sm_m is not None:
                sm_m.cpu()
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h1_qad_id] = rec
                _save_results(results)

    # ------------------------------------------------------------------
    # H2 RelaxQAT: Continuous Annealed 8b->4b + Cosine Blend QAD on H1 Teacher
    # ------------------------------------------------------------------
    h2_id = "H2_8m_hero_relaxqat_mtp3"
    if want("H2", h2_id) and not should_skip(h2_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h1_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h2_id,
                teacher_run_dir=RUNS_DIR / h1_fp32_id,
                train_rows=hero_joint_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="relaxqat",
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.15,
                rep_kl_weight=0.25,
                tool_kl_weight=0.50,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h2_id,
                "Hero-RelaxQAT",
                "8M",
                "8M Unified Hero + 5-ep RelaxQAT Annealed QAD (8b->4b, lam 0->1, exact Q4 final 25%)",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke and sm_m is not None:
                sm_m.cpu()
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h2_id] = rec
                _save_results(results)

    # ------------------------------------------------------------------
    # H3: 1M Capacity Floor Fix — (alpha=0.10, beta=0.05, Rep-KL) + MTP-3 + QAD
    # ------------------------------------------------------------------
    h3_fp32_id = "H3_1m_ab_low_mtp3_fp32"
    h3_qad_id = "H3_1m_ab_low_mtp3_qad"
    if (want("H3", h3_fp32_id) or want("H3", h3_qad_id)) and (
        not should_skip(h3_fp32_id) or (not (RUNS_DIR / h3_fp32_id / "best_model.pt").exists())
    ):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sd1, tok1, base_v1 = load_or_build_healed_base(
                "roneneldan/TinyStories-1M", 2048, train_rows, ts_train, ts_dev, special_tokens, device, smoke=args.smoke
            )
            mdl, cfg = train_hero_stage2(
                run_id=h3_fp32_id,
                model_name="roneneldan/TinyStories-1M",
                target_vocab=2048,
                healed_sd=sd1,
                tokenizer=tok1,
                base_vocab_size=base_v1,
                train_rows=train_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                seed=42,
                epochs=20,
                lr=5e-4,
                batch_size=32,
                replay_weight=0.10,
                kl_weight=0.05,
                replay_only_kl=True,
                with_mtp3=True,
                mtp_loss_weight=0.30,
                lora_r=0,
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h3_fp32_id,
                "Hero-1M",
                "1M",
                "1M 2k Stage 2 (a=0.10, b=0.05, Rep-KL) + Joint MTP-3 (INT4 PTQ)",
                mdl,
                tok1,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke:
                smoke_cache[h3_fp32_id] = (mdl.cpu(), tok1, cfg)
            else:
                del mdl
                results[h3_fp32_id] = rec
                _save_results(results)
            gc.collect()
            torch.cuda.empty_cache()

    if want("H3", h3_qad_id) and not should_skip(h3_qad_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h3_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h3_qad_id,
                teacher_run_dir=RUNS_DIR / h3_fp32_id,
                train_rows=train_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="ste",
                epochs=5,
                lr=1.5e-4,
                batch_size=32,
                replay_weight=0.10,
                rep_kl_weight=0.15,
                tool_kl_weight=0.50,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h3_qad_id,
                "Hero-1M",
                "1M",
                "1M 2k Stage 2 (a=0.10, b=0.05, Rep-KL) + Joint MTP-3 + 5-ep STE Q4_0 QAD",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h3_qad_id] = rec
                _save_results(results)

    # ------------------------------------------------------------------
    # H4: 8M Merged LoRA r=64 + Balanced Joint + (0.10, 0.05) + QAD
    # ------------------------------------------------------------------
    h4_fp32_id = "H4_8m_hero_lora64_fp32"
    h4_qad_id = "H4_8m_hero_lora64_qad"
    if (want("H4", h4_fp32_id) or want("H4", h4_qad_id)) and (
        not should_skip(h4_fp32_id) or (not (RUNS_DIR / h4_fp32_id / "best_model.pt").exists())
    ):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sd8, tok8, base_v8 = load_or_build_healed_base(
                "roneneldan/TinyStories-8M", 4096, train_rows, ts_train, ts_dev, special_tokens, device, smoke=args.smoke
            )
            mdl, cfg = train_hero_stage2(
                run_id=h4_fp32_id,
                model_name="roneneldan/TinyStories-8M",
                target_vocab=4096,
                healed_sd=sd8,
                tokenizer=tok8,
                base_vocab_size=base_v8,
                train_rows=hero_joint_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                seed=42,
                epochs=16,
                lr=1e-3,
                batch_size=32,
                replay_weight=0.10,
                kl_weight=0.05,
                replay_only_kl=True,
                with_mtp3=False,
                lora_r=64,
                extra_meta={"recipe": "hero_joint_n260_noise25_copy360_noarg200_marg2x"},
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h4_fp32_id,
                "Hero-LoRA64",
                "8M",
                "8M 4k Merged LoRA r=64 + Balanced Joint + (a=0.10, b=0.05, Rep-KL) (INT4 PTQ)",
                mdl,
                tok8,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke:
                smoke_cache[h4_fp32_id] = (mdl.cpu(), tok8, cfg)
            else:
                del mdl
                results[h4_fp32_id] = rec
                _save_results(results)
            gc.collect()
            torch.cuda.empty_cache()

    if want("H4", h4_qad_id) and not should_skip(h4_qad_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h4_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h4_qad_id,
                teacher_run_dir=RUNS_DIR / h4_fp32_id,
                train_rows=hero_joint_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="ste",
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.15,
                rep_kl_weight=0.25,
                tool_kl_weight=0.50,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h4_qad_id,
                "Hero-LoRA64",
                "8M",
                "8M 4k Merged LoRA r=64 + Balanced Joint + (a=0.10, b=0.05) + 5-ep STE Q4_0 QAD",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h4_qad_id] = rec
                _save_results(results)

    # ------------------------------------------------------------------
    # H1b / H2b: 8M Unified Hero v2 (Prompt+Replay KL (0.10, 0.05) + Lean
    # Clean-CAD/CopyAug + MTP-3 -> STE QAD vs RelaxQAT on Zero-Typo QAD)
    # ------------------------------------------------------------------
    h1b_fp32_id = "H1b_8m_unified_v2_mtp3_fp32"
    h1b_ste_id = "H1b_8m_unified_v2_mtp3_ste_qad"
    h2b_rel_id = "H2b_8m_unified_v2_mtp3_relaxqat"
    need_h1b_teacher = (
        want("H1b", h1b_fp32_id)
        or want("H1b", h1b_ste_id)
        or want("H2b", h2b_rel_id)
    )
    if need_h1b_teacher and (
        not should_skip(h1b_fp32_id) or (not (RUNS_DIR / h1b_fp32_id / "best_model.pt").exists())
    ):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sd8, tok8, base_v8 = load_or_build_healed_base(
                "roneneldan/TinyStories-8M", 4096, train_rows, ts_train, ts_dev, special_tokens, device, smoke=args.smoke
            )
            mdl, cfg = train_hero_stage2(
                run_id=h1b_fp32_id,
                model_name="roneneldan/TinyStories-8M",
                target_vocab=4096,
                healed_sd=sd8,
                tokenizer=tok8,
                base_vocab_size=base_v8,
                train_rows=hero_v2_s2_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                seed=42,
                epochs=14,
                lr=3e-4,
                batch_size=32,
                replay_weight=0.10,
                kl_weight=0.05,
                replay_only_kl=False,
                with_mtp3=True,
                mtp_loss_weight=0.30,
                lora_r=0,
                extra_meta={"recipe": "hero_v2_promptkl_n220_noise10_copy180_noarg100_marg2x"},
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h1b_fp32_id,
                "Hero-Unified-v2",
                "8M",
                "8M 4k Stage 2 (a=0.10, b=0.05, Prompt+Rep KL) + Lean Joint + MTP-3 (INT4 PTQ)",
                mdl,
                tok8,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke:
                smoke_cache[h1b_fp32_id] = (mdl.cpu(), tok8, cfg)
            else:
                del mdl
                results[h1b_fp32_id] = rec
                _save_results(results)
            gc.collect()
            torch.cuda.empty_cache()

    if want("H1b", h1b_ste_id) and not should_skip(h1b_ste_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h1b_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h1b_ste_id,
                teacher_run_dir=RUNS_DIR / h1b_fp32_id,
                train_rows=hero_v2_qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="ste",
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h1b_ste_id,
                "Hero-Unified-v2",
                "8M",
                "8M Unified Hero v2: Prompt+Rep KL (0.10,0.05) + Lean Joint + MTP-3 + 5-ep STE QAD",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke and sm_m is not None:
                sm_m.cpu()
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h1b_ste_id] = rec
                _save_results(results)

    if want("H2b", h2b_rel_id) and not should_skip(h2b_rel_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h1b_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h2b_rel_id,
                teacher_run_dir=RUNS_DIR / h1b_fp32_id,
                train_rows=hero_v2_qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="relaxqat",
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h2b_rel_id,
                "Hero-RelaxQAT-v2",
                "8M",
                "8M Unified Hero v2 + 5-ep RelaxQAT Annealed QAD (8b->4b, lam 0->1, exact Q4 final 25%)",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke and sm_m is not None:
                sm_m.cpu()
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h2b_rel_id] = rec
                _save_results(results)

    # ------------------------------------------------------------------
    # H3b: 1M Capacity Floor Fix v2 — Prompt+Replay KL (0.08, 0.05) + MTP-3 + RelaxQAT
    # ------------------------------------------------------------------
    h3b_fp32_id = "H3b_1m_ab_low_promptkl_mtp3_fp32"
    h3b_qad_id = "H3b_1m_ab_low_promptkl_mtp3_relaxqat"
    if (want("H3b", h3b_fp32_id) or want("H3b", h3b_qad_id)) and (
        not should_skip(h3b_fp32_id) or (not (RUNS_DIR / h3b_fp32_id / "best_model.pt").exists())
    ):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sd1, tok1, base_v1 = load_or_build_healed_base(
                "roneneldan/TinyStories-1M", 2048, train_rows, ts_train, ts_dev, special_tokens, device, smoke=args.smoke
            )
            mdl, cfg = train_hero_stage2(
                run_id=h3b_fp32_id,
                model_name="roneneldan/TinyStories-1M",
                target_vocab=2048,
                healed_sd=sd1,
                tokenizer=tok1,
                base_vocab_size=base_v1,
                train_rows=train_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                seed=42,
                epochs=20,
                lr=5e-4,
                batch_size=32,
                replay_weight=0.08,
                kl_weight=0.05,
                replay_only_kl=False,
                with_mtp3=True,
                mtp_loss_weight=0.30,
                lora_r=0,
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h3b_fp32_id,
                "Hero-1M-v2",
                "1M",
                "1M 2k Stage 2 (a=0.08, b=0.05, Prompt+Rep KL) + Joint MTP-3 (INT4 PTQ)",
                mdl,
                tok1,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke:
                smoke_cache[h3b_fp32_id] = (mdl.cpu(), tok1, cfg)
            else:
                del mdl
                results[h3b_fp32_id] = rec
                _save_results(results)
            gc.collect()
            torch.cuda.empty_cache()

    if want("H3b", h3b_qad_id) and not should_skip(h3b_qad_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h3b_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h3b_qad_id,
                teacher_run_dir=RUNS_DIR / h3b_fp32_id,
                train_rows=train_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="relaxqat",
                epochs=5,
                lr=1.5e-4,
                batch_size=32,
                replay_weight=0.12,
                rep_kl_weight=0.20,
                tool_kl_weight=0.50,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h3b_qad_id,
                "Hero-1M-v2",
                "1M",
                "1M 2k Stage 2 (a=0.08, b=0.05, Prompt+Rep KL) + Joint MTP-3 + 5-ep RelaxQAT",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h3b_qad_id] = rec
                _save_results(results)

    # ------------------------------------------------------------------
    # H5: Clean-First Teacher + Masked-Teacher Joint CAD/CopyAug QAD & RelaxQAT
    # Breaks the Clean-vs-Negation split by training an 81%+ clean FP32 MTP-3
    # teacher first, then injecting CAD negation + light CopyAug during 5-ep QAD
    # while masking teacher KL on synthetic CAD/CopyAug rows!
    # ------------------------------------------------------------------
    h5_fp32_id = "H5_8m_clean_teacher_mtp3_fp32"
    h5_ste_id = "H5_8m_clean_cad_mtp3_ste_qad"
    h5_rel_id = "H5_8m_clean_cad_mtp3_relaxqat"
    h5_teacher_rows = build_hero_joint_train_rows(
        base_train_rows=train_rows,
        seed=42,
        n_neg=0,
        noise_frac=0.0,
        n_copy_pos=0,
        n_no_arg_anchor=0,
        multi_arg_extra_copies=1,
    )
    h5_qad_rows = build_hero_joint_train_rows(
        base_train_rows=train_rows,
        seed=42,
        n_neg=260,
        noise_frac=0.0,
        n_copy_pos=180,
        n_no_arg_anchor=100,
        multi_arg_extra_copies=1,
    )
    need_h5_teacher = (
        want("H5", h5_fp32_id)
        or want("H5", h5_ste_id)
        or want("H5", h5_rel_id)
    )
    if need_h5_teacher and (
        not should_skip(h5_fp32_id) or (not (RUNS_DIR / h5_fp32_id / "best_model.pt").exists())
    ):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sd8, tok8, base_v8 = load_or_build_healed_base(
                "roneneldan/TinyStories-8M", 4096, train_rows, ts_train, ts_dev, special_tokens, device, smoke=args.smoke
            )
            mdl, cfg = train_hero_stage2(
                run_id=h5_fp32_id,
                model_name="roneneldan/TinyStories-8M",
                target_vocab=4096,
                healed_sd=sd8,
                tokenizer=tok8,
                base_vocab_size=base_v8,
                train_rows=h5_teacher_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                seed=42,
                epochs=14,
                lr=3e-4,
                batch_size=32,
                replay_weight=0.10,
                kl_weight=0.05,
                replay_only_kl=False,
                with_mtp3=True,
                mtp_loss_weight=0.30,
                lora_r=0,
                extra_meta={"recipe": "clean_teacher_ab_low_marg2x_mtp3"},
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h5_fp32_id,
                "Hero-CleanFirst",
                "8M",
                "8M 4k Clean-First Teacher: (a=0.10, b=0.05) + 2x Multi-Arg + MTP-3 (INT4 PTQ)",
                mdl,
                tok8,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke:
                smoke_cache[h5_fp32_id] = (mdl.cpu(), tok8, cfg)
            else:
                del mdl
                results[h5_fp32_id] = rec
                _save_results(results)
            gc.collect()
            torch.cuda.empty_cache()

    if want("H5", h5_ste_id) and not should_skip(h5_ste_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h5_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h5_ste_id,
                teacher_run_dir=RUNS_DIR / h5_fp32_id,
                train_rows=h5_qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="ste",
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                mask_synthetic_teacher_kl=True,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h5_ste_id,
                "Hero-CleanFirst",
                "8M",
                "8M Clean-First Teacher + Masked-KL Joint CAD/CopyAug + MTP-3 + 5-ep STE QAD",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke and sm_m is not None:
                sm_m.cpu()
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h5_ste_id] = rec
                _save_results(results)

    if want("H5", h5_rel_id) and not should_skip(h5_rel_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            sm_m, sm_t, sm_c = smoke_cache.get(h5_fp32_id, (None, None, None))
            mdl, tok, cfg = train_hero_qad(
                run_id=h5_rel_id,
                teacher_run_dir=RUNS_DIR / h5_fp32_id,
                train_rows=h5_qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="relaxqat",
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                mask_synthetic_teacher_kl=True,
                seed=42,
                smoke=args.smoke,
                smoke_teacher_model=sm_m,
                smoke_teacher_tok=sm_t,
                smoke_teacher_cfg=sm_c,
            )
            rec = evaluate_hero_run(
                h5_rel_id,
                "Hero-CleanFirst-RelaxQAT",
                "8M",
                "8M Clean-First Teacher + Masked-KL Joint CAD/CopyAug + MTP-3 + 5-ep RelaxQAT",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            if args.smoke and sm_m is not None:
                sm_m.cpu()
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h5_rel_id] = rec
                _save_results(results)

    # ------------------------------------------------------------------
    # H5b: Clean-First Teacher + Full-Coverage Masked-KL CAD (360) + Light Noise (12%)
    #      + CopyAug (180) -> 6-ep STE QAD vs RelaxQAT (reuses cached H5 FP32 teacher!)
    # ------------------------------------------------------------------
    h5b_ste_id = "H5b_8m_hero_unified_ste_qad"
    h5b_rel_id = "H5b_8m_hero_unified_relaxqat"
    h5b_qad_rows = build_hero_joint_train_rows(
        base_train_rows=train_rows,
        seed=42,
        n_neg=360,
        noise_frac=0.12,
        n_copy_pos=180,
        n_no_arg_anchor=120,
        multi_arg_extra_copies=1,
    )
    if want("H5b", h5b_ste_id) and not should_skip(h5b_ste_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            mdl, tok, cfg = train_hero_qad(
                run_id=h5b_ste_id,
                teacher_run_dir=RUNS_DIR / h5_fp32_id,
                train_rows=h5b_qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="ste",
                epochs=6,
                lr=1.2e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                mask_synthetic_teacher_kl=True,
                seed=42,
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h5b_ste_id,
                "Hero-CleanFirst-Full",
                "8M",
                "8M Clean-First Teacher + Masked-KL CAD(360)+Noise(12%)+CopyAug + MTP-3 + 6-ep STE QAD",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h5b_ste_id] = rec
                _save_results(results)

    if want("H5b", h5b_rel_id) and not should_skip(h5b_rel_id):
        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            mdl, tok, cfg = train_hero_qad(
                run_id=h5b_rel_id,
                teacher_run_dir=RUNS_DIR / h5_fp32_id,
                train_rows=h5b_qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                mode="relaxqat",
                epochs=6,
                lr=1.2e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                mask_synthetic_teacher_kl=True,
                seed=42,
                smoke=args.smoke,
            )
            rec = evaluate_hero_run(
                h5b_rel_id,
                "Hero-CleanFirst-RelaxQAT-Full",
                "8M",
                "8M Clean-First Teacher + Masked-KL CAD(360)+Noise(12%)+CopyAug + MTP-3 + 6-ep RelaxQAT",
                mdl,
                tok,
                cfg,
                test_clean,
                test_asr,
                real_asr_clean,
                real_asr_noisy,
                clinc_rows,
                curated_rows,
                unseen_ids,
                seen_slot_ids,
                device,
                smoke=args.smoke,
            )
            del mdl
            gc.collect()
            torch.cuda.empty_cache()
            if not args.smoke:
                results[h5b_rel_id] = rec
                _save_results(results)

    print("\n=== Hero Tool Suite Complete ===", flush=True)


if __name__ == "__main__":
    main()
