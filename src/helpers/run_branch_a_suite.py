"""Branch A Exploratory Bake-Off Suite for TinyTools (RTX 4080).

Systematically explores & benchmarks the highest-impact fine-tuning upgrades on one
unified scoreboard (`results/branch_a_results.json` -> `~/Projects/tinytools/EXPERIMENTS_LOG.md`):

  Group A1 — Stage 2 Scaling (1M / 3M / 8M) + Stage 2 + MTP-3 + Per-Slice Stats:
    - A1_1m_stage2_v2048_s42           (1M 2k Bal+Heal+Replay+KL)
    - A1_1m_stage2_mtp3_v2048_s42      (1M 2k Stage 2 + Joint MTP-3)
    - A1_3m_stage2_v2048_s42           (3M 2k Bal+Heal+Replay+KL)
    - A1_3m_stage2_mtp3_v2048_s42      (3M 2k Stage 2 + Joint MTP-3)
    - A1_8m_stage2_mtp3_v4096_s42      (8M 4k Stage 2 + Joint MTP-3)

  Group A2 — Joint Negation (CAD) + Noise + CopyAug + Replay-Only KL:
    - A2_8m_stage2_cad_noise_kl        (8M Stage 2 Replay-Only KL + CAD/Noise)
    - A2_8m_stage2_joint_all_mtp3      (8M Stage 2 Replay-Only KL + CAD/Noise + CopyAug + MTP-3)

  Group A3 — Quantization-Aware Distillation (STE Q4_0 QAD):
    - A3_1m_stage2_mtp3_qad            (1M Stage 2 + MTP-3 -> 5-ep QAD)
    - A3_8m_stage2_joint_mtp3_qad      (8M Joint Stage 2 + MTP-3 -> 5-ep QAD)

  Group A4 — Sensitivity Controls & SmolLM2-135M INT4 Diagnosis:
    - A4_8m_lora_r8 / r32 / r64        (LoRA rank sweep at 8M Stage 2)
    - A4_8m_ab_low (0.10, 0.05) & A4_8m_ab_high (0.50, 0.40)
    - A4_smollm2_135m_int4_diag        (Diagnose & fix SmolLM2 INT4 0% collapse)

All runs are cached by `run_id` under `runs/branch_a/` so the suite is 100% resumable.
Supports `--groups A1 A2 A3 A4` and `--smoke` (1-epoch sanity run).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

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
from helpers.scoreboard import log_journal_entry, rebuild_log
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
RUNS_DIR = REPO_ROOT / "runs" / "branch_a"
RES_PATH = REPO_ROOT / "results" / "branch_a_results.json"


def build_cad_noise_rows(base_train_rows: List[Dict], seed: int) -> List[Dict]:
    """Exact same leak-free CAD negation (~400) + 35% ASR-typo augmentation as train_sft.py."""
    rng = random.Random(seed + 777)
    neg_prefixes = [
        "do not ", "don't ", "dont ", "please do not ", "please don't ",
        "stop, do not ", "hold off, don't ", "never ", "no need to ", "actually don't ",
    ]
    pos_train = [r for r in base_train_rows if r["tool"] != NO_TOOL_LABEL]
    aug: List[Dict] = []
    for idx, r in enumerate(rng.sample(pos_train, min(400, len(pos_train)))):
        utt_neg = rng.choice(neg_prefixes) + r["utt"].strip().lower()
        aug.append({
            "id": f"aug_neg_{idx}",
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
    for idx, r in enumerate(rng.sample(base_train_rows, int(round(0.35 * len(base_train_rows))))):
        noisy_utt = perturb_asr_typo(r["utt"], rng)
        ex = dict(r)
        ex["id"] = f"aug_asr_{idx}"
        ex["utt"] = noisy_utt
        ex["prompt"] = format_prompt(noisy_utt)
        aug.append(ex)
    return aug


def get_or_build_healed_base(
    model_name: str,
    target_vocab: int,
    base_train_rows: List[Dict],
    ts_train: Sequence[str],
    ts_dev: Sequence[str],
    special_tokens: List[str],
    device: torch.device,
    smoke: bool = False,
) -> Tuple[Dict[str, torch.Tensor], PrunedByteBPETokenizer, int]:
    """Build (or load cached) balanced pruned tokenizer + healed base GPT-Neo state dict."""
    tag = f"{model_name.split('-')[-1].lower()}_v{target_vocab}"
    cache_dir = RUNS_DIR / "_healed_bases" / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    pt_path = cache_dir / "healed_base.pt"

    # Reuse existing 8M 4k healed base from bpb_study if available!
    orig_bpb_tok = REPO_ROOT / "runs" / "bpb_study" / "balanced_v4096_tokenizer.json"
    orig_bpb_pt = REPO_ROOT / "runs" / "bpb_study" / "base_4k_bal_healed.pt"
    if tag == "8m_v4096" and orig_bpb_tok.exists() and orig_bpb_pt.exists():
        tok = PrunedByteBPETokenizer.load(orig_bpb_tok)
        sd = torch.load(orig_bpb_pt, map_location="cpu", weights_only=True)
        base_v = tok.vocab_size - len(special_tokens)
        return sd, tok, base_v

    if tok_path.exists() and pt_path.exists() and not smoke:
        tok = PrunedByteBPETokenizer.load(tok_path)
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
        base_v = tok.vocab_size - len(special_tokens)
        return sd, tok, base_v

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
        batch_size=64,
        seq_len=256,
        lr=4e-4,
    )
    sd = {k: v.detach().cpu().clone() for k, v in healed.state_dict().items()}
    if not smoke:
        torch.save(sd, pt_path)
    del healed, adapted, raw_base
    torch.cuda.empty_cache()
    return sd, tok, base_v


def _build_gptneo_from_sd(model_name: str, tok: PrunedByteBPETokenizer, sd: Dict[str, torch.Tensor]) -> nn.Module:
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


def train_stage2_variant(
    run_id: str,
    model_name: str,
    target_vocab: int,
    healed_sd: Dict[str, torch.Tensor],
    tokenizer: PrunedByteBPETokenizer,
    base_vocab_size: int,
    base_train_rows: List[Dict],
    val_rows: List[Dict],
    ts_train: Sequence[str],
    device: torch.device,
    seed: int = 42,
    epochs: int = 12,
    lr: float = 3e-4,
    batch_size: int = 32,
    replay_weight: float = 0.25,
    kl_weight: float = 0.20,
    replay_only_kl: bool = False,
    augment_copy: bool = False,
    augment_robust: bool = False,
    with_mtp3: bool = False,
    mtp_loss_weight: float = 0.30,
    lora_r: int = 0,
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
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out_dir / "tokenizer.json")
    if smoke:
        epochs = 1

    backbone = _build_gptneo_from_sd(model_name, tokenizer, healed_sd).to(device)
    ref_model = _build_gptneo_from_sd(model_name, tokenizer, healed_sd).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    hooks = []
    if lora_r > 0:
        assert not with_mtp3, "LoRA sweep is backbone-only"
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
        model = MTPGPTNeo(backbone=backbone, num_mtp_heads=3, mtp_loss_weight=mtp_loss_weight, hidden_mult=1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        model = backbone
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    train_rows = list(base_train_rows)
    if augment_robust:
        train_rows = train_rows + build_cad_noise_rows(base_train_rows, seed=seed)
    if augment_copy:
        train_rows = train_rows + build_copy_augmentation_rows(base_train_rows, seed=seed)
    random.Random(seed + 2026).shuffle(train_rows)
    if smoke:
        train_rows = train_rows[:128]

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
    print(f"\n=== Training {run_id} (rows={len(train_rows)}, ep={epochs}, mtp={with_mtp3}, lora={lora_r}) ===", flush=True)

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

        # Val CE on backbone
        bb_eval = model.backbone if with_mtp3 else model
        v_ce = evaluate_loss(bb_eval, val_loader, device, is_hnet=False)["val_ce"]
        if v_ce < best_val:
            best_val = v_ce
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs):
            print(f"  [{run_id}] ep {ep:2d}/{epochs} | tool_ce={tot_tool/max(n_st,1):.4f} | val_ce={v_ce:.4f} | {time.time()-t0:.1f}s", flush=True)

    for h in hooks:
        h.remove()
    del ref_model

    assert best_sd is not None
    model.load_state_dict(best_sd)
    if lora_r > 0:
        model = merge_and_unwrap_lora(model)
    model.to(device).eval()

    mem = compute_model_memory_stats(model)
    torch.save(model.state_dict(), out_dir / "best_model.pt")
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
        "seed": seed,
        "replay_weight": replay_weight,
        "kl_weight": kl_weight,
        "replay_only_kl": replay_only_kl,
        "augment_copy": augment_copy,
        "augment_robust": augment_robust,
        "lora_r": lora_r,
        "best_val_ce": round(best_val, 5),
        "train_time_s": round(time.time() - t0, 1),
        "memory": mem,
    }
    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return model, cfg


def train_qad_polish(
    run_id: str,
    teacher_run_dir: Path,
    base_train_rows: List[Dict],
    val_rows: List[Dict],
    ts_train: Sequence[str],
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-4,
    seed: int = 42,
    smoke: bool = False,
) -> Tuple[nn.Module, PrunedByteBPETokenizer, Dict]:
    """Quantization-Aware Distillation (STE Q4_0 + FP32 teacher soft-logit KL) polish."""
    out_dir = RUNS_DIR / run_id
    t_cfg = json.loads((teacher_run_dir / "train_config.json").read_text(encoding="utf-8"))
    is_mtp = t_cfg.get("arch") == "gptneo_mtp"

    if (out_dir / "best_model.pt").exists() and (out_dir / "train_config.json").exists() and not smoke:
        print(f"  [Cache Hit] {run_id}", flush=True)
        cfg = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8"))
        if is_mtp:
            m, tk, _ = load_mtp_run(out_dir, device)
        else:
            m, tk, _ = load_trained_run(out_dir, device)
        return m, tk, cfg

    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        epochs = 1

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

    n_wrap = enable_q4_qat(student, group_size=64)
    print(f"\n=== QAD Polish: {run_id} (from {teacher_run_dir.name}, wrapped {n_wrap} Q4_0 modules) ===", flush=True)

    train_rows = list(base_train_rows)
    if t_cfg.get("augment_robust"):
        train_rows = train_rows + build_cad_noise_rows(base_train_rows, seed=seed)
    if t_cfg.get("augment_copy"):
        train_rows = train_rows + build_copy_augmentation_rows(base_train_rows, seed=seed)
    random.Random(seed + 999).shuffle(train_rows)
    if smoke:
        train_rows = train_rows[:128]

    train_ds = ToolSFTDataset(train_rows, tok, "compact", max_len=384)
    val_ds = ToolSFTDataset(val_rows[: (64 if smoke else len(val_rows))], tok, "compact", max_len=384)
    collate_fn = make_collate_fn(tok.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    replay_ds = PackedLMDataset(ts_train[: (300 if smoke else len(ts_train))], tok, seq_len=128)
    replay_loader = DataLoader(replay_ds, batch_size=16, shuffle=True, drop_last=True)
    replay_iter = iter(replay_loader)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(len(train_loader) * epochs, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    best_val = float("inf")
    best_sd = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        for batch in train_loader:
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
            with torch.no_grad():
                t_logits = t_bb(input_ids=ii, attention_mask=am).logits
            loss = loss + 0.5 * qad_kl_loss(s_logits[:, :-1, :], t_logits[:, :-1, :], t_mask, temperature=2.0)

            # Replay + soft-logit QAD on general English (prevents INT4 BPB spike!)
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
            loss = loss + 0.25 * out_rep.loss + 0.35 * qad_kl_loss(
                out_rep.logits[:, :-1, :], t_rep_l[:, :-1, :], rep_mask, temperature=2.0
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()

        bb_eval = student.backbone if is_mtp else student
        v_ce = evaluate_loss(bb_eval, val_loader, device, is_hnet=False)["val_ce"]
        if v_ce < best_val:
            best_val = v_ce
            # Snapshot unwrapped state cleanly
            disable_q4_qat(student)
            best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            enable_q4_qat(student, group_size=64)
        print(f"  [{run_id}] QAD ep {ep}/{epochs} | fake-INT4 val_ce={v_ce:.4f} | {time.time()-t0:.1f}s", flush=True)

    disable_q4_qat(student)
    del teacher
    assert best_sd is not None
    student.load_state_dict(best_sd)
    student.to(device).eval()

    mem = compute_model_memory_stats(student)
    torch.save(student.state_dict(), out_dir / "best_model.pt")
    cfg = dict(t_cfg)
    cfg.update({
        "run_id": run_id,
        "teacher_run": teacher_run_dir.name,
        "qad_epochs": epochs,
        "qad_lr": lr,
        "best_val_ce": round(best_val, 5),
        "train_time_s": round(time.time() - t0, 1),
        "memory": mem,
    })
    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return student, tok, cfg


def evaluate_branch_a_run(
    run_id: str,
    branch: str,
    scale: str,
    desc: str,
    model: nn.Module,
    tok: PrunedByteBPETokenizer,
    cfg: Dict,
    test_clean: List[Dict],
    test_asr: List[Dict],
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

    bpb_fp32 = evaluate_tinystories_bpb(bb_fp32, tok, is_hnet=False, device=device)
    q_full = apply_simulated_weight_quantization(model, "int4").to(device)
    q_full.eval()
    q_bb = q_full.backbone if is_mtp else q_full
    bpb_int4 = evaluate_tinystories_bpb(q_bb, tok, is_hnet=False, device=device)

    tc = test_clean[:40] if smoke else test_clean
    ta = test_asr[:40] if smoke else test_asr
    cl = clinc_rows[:40] if smoke else clinc_rows
    ch = curated_rows[:16] if smoke else curated_rows

    cln_u, _ = evaluate_split(q_bb, tok, tc, "compact", False, device, batch_size=32)
    cln_t, cln_t_preds = evaluate_split_constrained(q_bb, tok, tc, False, device, batch_size=32)
    asr_t, _ = evaluate_split_constrained(q_bb, tok, ta, False, device, batch_size=32)
    clinc_t, _ = evaluate_split_constrained(q_bb, tok, cl, False, device, batch_size=32)
    chal_t, _ = evaluate_split_constrained(q_bb, tok, ch, False, device, batch_size=32)
    ss_t = unseen_seen_metrics(cln_t_preds, unseen_ids, seen_slot_ids)

    mtp_pass_sp = None
    mtp_dec_sp = None
    bit_exact = None
    if is_mtp:
        # Verify 100% lossless bit-exactness + compute real decode speedup with +SpanTrie!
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
        "negation_12": chal_t["by_slice"].get("negation_cancel", {}).get("exact_match"),
        "clinc_oos": clinc_t["overall"]["exact_match"],
        "bpb_fp32": round(bpb_fp32["tinystories_bpb"], 3),
        "bpb_int4": round(bpb_int4["tinystories_bpb"], 3),
        "mtp_pass_speedup": mtp_pass_sp,
        "mtp_decode_speedup": mtp_dec_sp,
        "bit_exact": bit_exact,
        "status": "CANDIDATE",
    }
    print(
        f"  [Eval] {run_id:34s} | {rec['int4_mb']:.2f}MB | ClnT={rec['clean_em_trie']:.1f}% "
        f"(Free={rec['clean_em_free']:.1f}%) | Un72={rec['m_un72_trie']:.1f}% | "
        f"Noise={rec['synth_noise_em']:.1f}% | Neg={rec['negation_12']}% | "
        f"OOS={rec['clinc_oos']:.1f}% | BPB4={rec['bpb_int4']:.2f} | MTP={mtp_dec_sp}",
        flush=True,
    )
    return rec


@torch.no_grad()
def _quantize_custom(model: nn.Module, skip_embed: bool, asymmetric: bool, group_size: int = 64) -> nn.Module:
    """Diagnostic INT4 quantization modes for SmolLM2-135M."""
    qm = copy.deepcopy(model)
    seen = set()
    for name, p in qm.named_parameters():
        if p.data_ptr() in seen or p.ndim < 2:
            continue
        seen.add(p.data_ptr())
        if skip_embed and ("embed" in name or "lm_head" in name):
            continue
        w = p.data.float()
        orig = w.shape
        flat = w.reshape(-1)
        pad = (group_size - (flat.numel() % group_size)) % group_size
        fp = F.pad(flat, (0, pad)) if pad else flat
        g = fp.view(-1, group_size)
        if asymmetric:
            gmin = g.amin(dim=1, keepdim=True)
            gmax = g.amax(dim=1, keepdim=True)
            scale = (gmax - gmin).clamp(min=1e-8) / 15.0
            q = torch.clamp(torch.round((g - gmin) / scale), 0.0, 15.0)
            deq = (q * scale + gmin).reshape(-1)[: flat.numel()].view(orig)
        else:
            scale = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
            q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
            deq = (q * scale).reshape(-1)[: flat.numel()].view(orig)
        p.data.copy_(deq.to(p.dtype))
    return qm


def run_smollm2_int4_diagnostic(device: torch.device, smoke: bool = False) -> Dict:
    """Diagnose why SmolLM2-135M collapsed to 0% under naive symmetric INT4 & evaluate fair Q4_K_M-style INT4."""
    from helpers.fix_external_baselines import eval_smollm

    print("\n=== A4 Diagnostic: SmolLM2-135M INT4 Quantization & Fair Tuning ===", flush=True)
    model_name = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    mem = compute_model_memory_stats(model)

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    test_clean = load_jsonl(DATA_DIR / "test_clean.jsonl")[: (40 if smoke else None)]
    test_asr = load_jsonl(DATA_DIR / "test_asr_typo.jsonl")[: (40 if smoke else None)]
    clinc_rows = load_clinc_oos(500)[: (40 if smoke else 250)]

    if smoke:
        train_rows = train_rows[:128]
        val_rows = val_rows[:64]

    samples = []
    for r in train_rows:
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        t_ids = tok.encode(r["target_json"], add_special_tokens=False) + [tok.eos_token_id]
        samples.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))

    def collate(batch):
        mx = max(len(x[0]) for x in batch)
        B = len(batch)
        ii = torch.full((B, mx), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((B, mx), dtype=torch.long)
        lb = torch.full((B, mx), -100, dtype=torch.long)
        for i, (ids, l) in enumerate(batch):
            L = len(ids)
            ii[i, :L] = torch.tensor(ids)
            am[i, :L] = 1
            lb[i, :L] = torch.tensor(l)
        return {"input_ids": ii, "attention_mask": am, "labels": lb}

    loader = DataLoader(samples, batch_size=16, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    epochs = 1 if smoke else 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(len(loader) * epochs, 1))
    for ep in range(1, epochs + 1):
        model.train()
        for b in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(
                    input_ids=b["input_ids"].to(device),
                    attention_mask=b["attention_mask"].to(device),
                    labels=b["labels"].to(device),
                )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    fp_cln = eval_smollm(model, tok, test_clean, device)
    modes = {}
    for mname, skip_emb, asym in [
        ("sym_all", False, False),
        ("sym_keep_emb", True, False),
        ("asym_all", False, True),
        ("asym_keep_emb", True, True),
    ]:
        qm = _quantize_custom(model, skip_embed=skip_emb, asymmetric=asym).to(device)
        cln = eval_smollm(qm, tok, test_clean, device)
        asr = eval_smollm(qm, tok, test_asr, device)
        oos = eval_smollm(qm, tok, clinc_rows, device)
        modes[mname] = {
            "clean_em": cln["overall"]["exact_match"],
            "syntax": cln["overall"]["syntax_valid"],
            "tool_acc": cln["overall"]["tool_acc"],
            "asr_em": asr["overall"]["exact_match"],
            "clinc_oos": oos["overall"]["exact_match"],
        }
        print(f"  [SmolLM2-135M {mname:14s}] ClnEM={cln['overall']['exact_match']:.1f}% Syn={cln['overall']['syntax_valid']:.1f}% ASR={asr['overall']['exact_match']:.1f}% OOS={oos['overall']['exact_match']:.1f}%", flush=True)
        del qm
        torch.cuda.empty_cache()

    best_mode = max(modes.items(), key=lambda kv: kv[1]["clean_em"])
    del model
    torch.cuda.empty_cache()
    return {
        "id": "A4_smollm2_135m_int4_fixed",
        "branch": "External",
        "scale": "Ext",
        "description": f"SmolLM2-135M tuned JSON SFT ({best_mode[0]} INT4)",
        "params_m": round(mem["total_params"] / 1e6, 1),
        "int4_mb": mem["int4_mb"],
        "clean_em_free": best_mode[1]["clean_em"],
        "tool_acc": best_mode[1]["tool_acc"],
        "synth_noise_em": best_mode[1]["asr_em"],
        "clinc_oos": best_mode[1]["clinc_oos"],
        "status": "CONTROL",
        "notes": f"FP32={fp_cln['overall']['exact_match']:.1f}%; modes={json.dumps(modes)}",
    }


def _save_progress(results: Dict[str, Dict]) -> None:
    RES_PATH.write_text(json.dumps({"runs": results, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), encoding="utf-8")
    rebuild_log()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["A1", "A2", "A3", "A4"], choices=["A1", "A2", "A3", "A4"])
    ap.add_argument("--only", nargs="*", default=None, help="Optional list of specific run IDs to execute")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict] = {}
    if RES_PATH.exists() and not args.smoke:
        results = json.loads(RES_PATH.read_text(encoding="utf-8")).get("runs", {})

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    test_clean = load_jsonl(DATA_DIR / "test_clean.jsonl")
    test_asr = load_jsonl(DATA_DIR / "test_asr_typo.jsonl")
    meta = json.loads((DATA_DIR / "schema_meta.json").read_text(encoding="utf-8"))
    special_tokens = list(meta["special_tokens"])
    clinc_rows = load_clinc_oos(500)
    curated_rows = build_curated_rows()

    # Exact unseen/seen slot partition matching run_bpb_preservation_study.py
    train_slot_vals = {v.strip().lower() for r in train_rows for v in r["args"].values()}
    unseen_ids = {r["id"] for r in test_clean if r["args"] and any(v.strip().lower() not in train_slot_vals for v in r["args"].values())}
    seen_slot_ids = {r["id"] for r in test_clean if r["args"] and r["id"] not in unseen_ids}

    ts_train, ts_dev = load_tinystories_train_corpus(
        val_cache_path=DATA_DIR / "tinystories_val120.jsonl",
        train_cache_path=DATA_DIR / "tinystories_train_4000.jsonl",
    )

    healed_cache: Dict[Tuple[str, int], Tuple[Dict, PrunedByteBPETokenizer, int]] = {}

    def get_healed(mname: str, v: int):
        if (mname, v) not in healed_cache:
            healed_cache[(mname, v)] = get_or_build_healed_base(
                mname, v, train_rows, ts_train, ts_dev, special_tokens, device, smoke=args.smoke
            )
        return healed_cache[(mname, v)]

    def run_and_record(spec: Dict) -> None:
        rid = spec["id"]
        if args.only and rid not in args.only:
            return
        if rid in results and not args.smoke:
            print(f"  [Already Evaluated] {rid}", flush=True)
            return
        sd, tok, base_v = get_healed(spec["model_name"], spec["vocab"])
        mdl, cfg = train_stage2_variant(
            run_id=rid,
            model_name=spec["model_name"],
            target_vocab=spec["vocab"],
            healed_sd=sd,
            tokenizer=tok,
            base_vocab_size=base_v,
            base_train_rows=train_rows,
            val_rows=val_rows,
            ts_train=ts_train,
            device=device,
            seed=spec.get("seed", 42),
            epochs=spec.get("epochs", 12),
            lr=spec.get("lr", 3e-4),
            replay_weight=spec.get("alpha", 0.25),
            kl_weight=spec.get("beta", 0.20),
            replay_only_kl=spec.get("replay_only_kl", False),
            augment_copy=spec.get("augment_copy", False),
            augment_robust=spec.get("augment_robust", False),
            with_mtp3=spec.get("with_mtp3", False),
            lora_r=spec.get("lora_r", 0),
            smoke=args.smoke,
        )
        rec = evaluate_branch_a_run(
            rid, spec["branch"], spec["scale"], spec["desc"],
            mdl, tok, cfg, test_clean, test_asr, clinc_rows, curated_rows,
            unseen_ids, seen_slot_ids, device, smoke=args.smoke,
        )
        del mdl
        gc.collect()
        torch.cuda.empty_cache()
        if not args.smoke:
            results[rid] = rec
            _save_progress(results)

    # ---------------- Group A1: Stage 2 Scaling + MTP-3 ----------------
    if "A1" in args.groups:
        a1_specs = [
            {"id": "A1_1m_stage2_v2048_s42", "branch": "BranchA-Scaling", "scale": "1M", "model_name": "roneneldan/TinyStories-1M", "vocab": 2048, "epochs": 16, "lr": 5e-4, "desc": "1M 2k Stage 2 (Bal+Heal+Rep+KL)"},
            {"id": "A1_1m_stage2_mtp3_v2048_s42", "branch": "BranchA-Scaling", "scale": "1M", "model_name": "roneneldan/TinyStories-1M", "vocab": 2048, "epochs": 18, "lr": 5e-4, "with_mtp3": True, "desc": "1M 2k Stage 2 + Joint MTP-3"},
            {"id": "A1_3m_stage2_v2048_s42", "branch": "BranchA-Scaling", "scale": "3M", "model_name": "roneneldan/TinyStories-3M", "vocab": 2048, "epochs": 14, "lr": 3e-4, "desc": "3M 2k Stage 2 (Bal+Heal+Rep+KL)"},
            {"id": "A1_3m_stage2_mtp3_v2048_s42", "branch": "BranchA-Scaling", "scale": "3M", "model_name": "roneneldan/TinyStories-3M", "vocab": 2048, "epochs": 16, "lr": 3e-4, "with_mtp3": True, "desc": "3M 2k Stage 2 + Joint MTP-3"},
            {"id": "A1_8m_stage2_mtp3_v4096_s42", "branch": "BranchA-Scaling", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 16, "lr": 3e-4, "with_mtp3": True, "desc": "8M 4k Stage 2 + Joint MTP-3"},
        ]
        for s in a1_specs:
            run_and_record(s)

    # ---------------- Group A2: Joint CAD/Noise + CopyAug + Replay-Only KL ----------------
    if "A2" in args.groups:
        a2_specs = [
            {"id": "A2_8m_stage2_cad_noise_kl", "branch": "BranchA-Joint", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 16, "lr": 3e-4, "replay_only_kl": True, "augment_robust": True, "desc": "8M Stage 2 (Replay-Only KL) + CAD/Noise"},
            {"id": "A2_8m_stage2_joint_all_mtp3", "branch": "BranchA-Joint", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 20, "lr": 3e-4, "replay_only_kl": True, "augment_robust": True, "augment_copy": True, "with_mtp3": True, "desc": "8M Stage 2 (Rep-KL) + CAD/Noise + CopyAug + MTP-3"},
        ]
        for s in a2_specs:
            run_and_record(s)

    # ---------------- Group A3: QAT / QAD Polish ----------------
    if "A3" in args.groups:
        qad_pairs = [
            ("A3_1m_stage2_mtp3_qad", "A1_1m_stage2_mtp3_v2048_s42", "1M", "1M Stage 2 + MTP-3 + 5-ep STE QAD"),
            ("A3_8m_stage2_mtp3_qad", "A1_8m_stage2_mtp3_v4096_s42", "8M", "8M Stage 2 + MTP-3 + 5-ep STE QAD"),
            ("A3_8m_joint_mtp3_qad", "A2_8m_stage2_joint_all_mtp3", "8M", "8M Joint All + MTP-3 + 5-ep STE QAD"),
        ]
        for rid, teacher_id, scale, desc in qad_pairs:
            if args.only and rid not in args.only:
                continue
            if rid in results and not args.smoke:
                print(f"  [Already Evaluated] {rid}", flush=True)
                continue
            t_dir = RUNS_DIR / teacher_id
            if not (t_dir / "best_model.pt").exists():
                print(f"  [Skip QAD] Teacher {teacher_id} not found yet.", flush=True)
                continue
            mdl, tok, cfg = train_qad_polish(
                rid, t_dir, train_rows, val_rows, ts_train, device, epochs=5, lr=1e-4, seed=42, smoke=args.smoke
            )
            rec = evaluate_branch_a_run(
                rid, "BranchA-QAT", scale, desc,
                mdl, tok, cfg, test_clean, test_asr, clinc_rows, curated_rows,
                unseen_ids, seen_slot_ids, device, smoke=args.smoke,
            )
            del mdl
            torch.cuda.empty_cache()
            if not args.smoke:
                results[rid] = rec
                _save_progress(results)

    # ---------------- Group A4: Sensitivity Sweeps + SmolLM2 INT4 Diagnostic ----------------
    if "A4" in args.groups:
        a4_specs = [
            {"id": "A4_8m_lora_r8", "branch": "BranchA-Sensitivity", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 14, "lr": 1e-3, "beta": 0.15, "lora_r": 8, "desc": "8M Stage 2 + Merged LoRA r=8"},
            {"id": "A4_8m_lora_r32", "branch": "BranchA-Sensitivity", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 14, "lr": 1e-3, "beta": 0.15, "lora_r": 32, "desc": "8M Stage 2 + Merged LoRA r=32"},
            {"id": "A4_8m_lora_r64", "branch": "BranchA-Sensitivity", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 14, "lr": 1e-3, "beta": 0.15, "lora_r": 64, "desc": "8M Stage 2 + Merged LoRA r=64"},
            {"id": "A4_8m_ab_low", "branch": "BranchA-Sensitivity", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 12, "lr": 3e-4, "alpha": 0.10, "beta": 0.05, "desc": "8M Stage 2 sensitivity (alpha=0.10, beta=0.05)"},
            {"id": "A4_8m_ab_high", "branch": "BranchA-Sensitivity", "scale": "8M", "model_name": "roneneldan/TinyStories-8M", "vocab": 4096, "epochs": 12, "lr": 3e-4, "alpha": 0.50, "beta": 0.40, "desc": "8M Stage 2 sensitivity (alpha=0.50, beta=0.40)"},
        ]
        for s in a4_specs:
            run_and_record(s)

        if (not args.only or "A4_smollm2_135m_int4_fixed" in args.only) and ("A4_smollm2_135m_int4_fixed" not in results or args.smoke):
            sm_rec = run_smollm2_int4_diagnostic(device, smoke=args.smoke)
            if not args.smoke:
                results[sm_rec["id"]] = sm_rec
                _save_progress(results)

    print("\n=== Branch A Requested Groups Complete ===", flush=True)


if __name__ == "__main__":
    main()
