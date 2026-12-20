"""Base TinyTools Multi-Seed Validation & Soft-MTP A/B Suite (RTX 4080, Polite Shared GPU).

Validates the 3 base TinyTools Hugging Face release tiers with 3-seed statistical rigor
(s42, s43, s44) and runs a controlled A/B test of the 2026 Soft-MTP gradient-recovery
upgrade (arXiv:2610.38331):

  Phase 1 — Soft-MTP A/B Test on 8M s42:
    - Baseline (cached): H5_8m_clean_cad_mtp3_relaxqat
      (Clean-First Stage 2 (a=0.10, b=0.05, 2x multi-arg) + standard MTP-3
       -> 5-ep Masked-KL RelaxQAT with CAD negation + light CopyAug)
    - Candidate: SoftMTP_8m_s42
      (Identical recipe & MTPGPTNeo state_dict, replacing hard-target MTP CE with
       Soft-MTP stopped-gradient KL self-distillation from main NTP head -> MTP heads)
    - Winner becomes the 8M Release Flagship.

  Phase 2 — 3-Seed Validation (s42, s43, s44) for All 3 Base Release Tiers:
    - TinyTools-8M (4.40 MB INT4, v4096, MTP-3, RelaxQAT): winning 8M flagship x 3 seeds
    - TinyTools-3M (1.17 MB INT4, v2048, MTP-3, RelaxQAT): Clean-First Stage-2
      (a=0.15, b=0.10, 2x multi-arg) -> 5-ep Masked-KL RelaxQAT w/ light CAD negation
    - TinyTools-1M (0.36 MB INT4, v2048, MTP-3, RelaxQAT): Stage-2 (a=0.25, b=0.20,
      matching A3_1m_stage2_mtp3_qad BPB-preserving recipe) -> 5-ep RelaxQAT

Writes exclusively to:
  - runs/release_multiseed/
  - results/release_multiseed_results.json

Strict GPU Civility:
  - Acquires `gpu_guard.polite_gpu_slot(owner="release-val", min_free_mb=4096)` per run.
  - Calls `gpu_guard.check_yield_between_epochs(owner="release-val", min_free_mb=2048)` each epoch.
  - Keeps batch_size <= 32 and frees CUDA cache after every run.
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
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import gpu_guard
from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import load_jsonl
from helpers.run_hero_tool_suite import (
    MaskedQADDataset,
    RelaxQATState,
    _build_gptneo_from_sd,
    build_hero_joint_train_rows,
    disable_relax_qat,
    enable_relax_qat,
    evaluate_hero_run,
    load_or_build_healed_base,
    make_masked_qad_collate_fn,
    relax_qat_schedule,
)
from helpers.run_mtp_study import load_mtp_run
from mtp_model import MTPGPTNeo
from qat import qad_kl_loss
from run_bpb_preservation_study import PackedLMDataset, load_tinystories_train_corpus
from train_sft import ToolSFTDataset, evaluate_loss, make_collate_fn, set_seed
from vocab_prune import PrunedByteBPETokenizer, compute_model_memory_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs" / "release_multiseed"
RES_PATH = REPO_ROOT / "results" / "release_multiseed_results.json"
HERO_RUNS_DIR = REPO_ROOT / "runs" / "hero_tool"
HERO_RES_PATH = REPO_ROOT / "results" / "hero_tool_results.json"
BRANCH_A_RUNS_DIR = REPO_ROOT / "runs" / "branch_a"
OWNER = "release-val"

SEEDS = [42, 43, 44]

SUMMARY_METRICS = [
    "clean_em_free",
    "clean_em_trie",
    "tool_acc",
    "multi_arg_em",
    "m_un72_trie",
    "c_un12_trie",
    "synth_noise_em",
    "real_asr_clean_em",
    "real_asr_clean_tool",
    "real_asr_noisy_em",
    "real_asr_noisy_tool",
    "negation_12",
    "clinc_oos",
    "bpb_fp32",
    "bpb_int4",
    "mtp_pass_speedup",
    "mtp_decode_speedup",
]


# ---------------------------------------------------------------------------
# Soft-MTP (arXiv:2610.38331) Local Forward Helper — Zero Extra Params/RAM
# ---------------------------------------------------------------------------


def forward_mtp_with_mode(
    model: MTPGPTNeo,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    labels: torch.Tensor,
    soft_mtp: bool = False,
) -> Dict[str, torch.Tensor]:
    """Run MTPGPTNeo forward with either standard hard-CE MTP or Soft-MTP KL recovery.

    Standard MTP CE has gradient (p_k - e_y) = (p_k - q_ntp) + (q_ntp - e_y), where
    the hard-target residual (q_ntp - e_y) has low SNR and interferes with the shared
    backbone. Soft-MTP (Teoh, Oct 2026, arXiv:2610.38331) drops the noisy residual by
    aligning each lookahead head k against the stopped-gradient main NTP distribution
    q_ntp at position t+k via exact forward KL D_KL(sg(q_ntp) || p_k), whose gradient
    is strictly (p_k - q_ntp) with zero extra parameters and identical MTPGPTNeo state_dict.
    """
    if not soft_mtp:
        return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    t_out = model.backbone.transformer(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    h0 = t_out.last_hidden_state  # (B, T, d)
    main_logits = model.backbone.lm_head(h0)  # (B, T, V)

    shift_logits = main_logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    ntp_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    _, T = input_ids.shape
    wte = model.backbone.transformer.wte
    lm_head = model.backbone.lm_head

    mtp_losses: List[torch.Tensor] = []
    h_cur = h0
    valid_mask = labels[:, 1:] != -100  # (B, T-1), aligned with t = 0..T-2

    for k, head in enumerate(model.mtp_heads, start=1):
        L_k = T - k - 1
        if L_k <= 0:
            break
        h_in = h_cur[:, :L_k, :]
        tok_in = input_ids[:, k : k + L_k]
        tgt = labels[:, k + 1 : k + 1 + L_k]

        valid_k = valid_mask[:, :L_k] & (tgt != -100)
        h_next = head(h_in, wte(tok_in))
        logits_k = lm_head(h_next)

        if int(valid_k.sum().item()) > 0:
            # Main NTP head at position t+k predicts labels[:, t+k+1]
            ntp_target_logits = main_logits[:, k : k + L_k, :].detach().float()
            q_ntp = F.softmax(ntp_target_logits, dim=-1)
            log_q_ntp = F.log_softmax(ntp_target_logits, dim=-1)
            log_p_mtp = F.log_softmax(logits_k.float(), dim=-1)
            kl_per_tok = (q_ntp * (log_q_ntp - log_p_mtp)).sum(dim=-1)
            mtp_losses.append(kl_per_tok[valid_k].mean())

        h_cur = h_next
        valid_mask = valid_k

    if mtp_losses:
        mtp_mean = torch.stack(mtp_losses).mean()
        total_loss = ntp_loss + model.mtp_loss_weight * mtp_mean
    else:
        mtp_mean = torch.zeros_like(ntp_loss)
        total_loss = ntp_loss

    return {
        "loss": total_loss,
        "ce_loss": ntp_loss,
        "mtp_loss": mtp_mean,
        "logits": main_logits,
    }


# ---------------------------------------------------------------------------
# Local Stage-2 & RelaxQAT Trainers (Write ONLY to runs/release_multiseed/)
# ---------------------------------------------------------------------------


def train_stage2_release(
    run_id: str,
    model_name: str,
    target_vocab: int,
    healed_sd: Dict[str, torch.Tensor],
    tokenizer: PrunedByteBPETokenizer,
    train_rows: List[Dict],
    val_rows: List[Dict],
    ts_train: Sequence[str],
    device: torch.device,
    seed: int = 42,
    epochs: int = 14,
    lr: float = 3e-4,
    batch_size: int = 32,
    replay_weight: float = 0.10,
    kl_weight: float = 0.05,
    replay_only_kl: bool = False,
    mtp_loss_weight: float = 0.30,
    soft_mtp: bool = False,
    extra_meta: Optional[Dict] = None,
    smoke: bool = False,
) -> Tuple[MTPGPTNeo, Dict, Path]:
    out_dir = RUNS_DIR / run_id
    if not smoke and (out_dir / "best_model.pt").exists() and (out_dir / "train_config.json").exists():
        print(f"  [Cache Hit] {run_id}", flush=True)
        cfg = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8"))
        mdl, _, _ = load_mtp_run(out_dir, device)
        return mdl, cfg, out_dir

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

    model = MTPGPTNeo(
        backbone=backbone,
        num_mtp_heads=3,
        mtp_loss_weight=mtp_loss_weight,
        hidden_mult=1,
    ).to(device)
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
        f"\n=== Stage-2 Training {run_id} (seed={seed}, rows={len(train_rows)}, ep={epochs}, "
        f"lr={lr}, a={replay_weight}, b={kl_weight}, soft_mtp={soft_mtp}) ===",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        tot_tool = 0.0
        tot_mtp = 0.0
        n_st = 0
        for batch in train_loader:
            ii = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            lb = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out_t = forward_mtp_with_mode(model, ii, am, lb, soft_mtp=soft_mtp)
                loss = out_t["loss"]
                tool_logits = out_t["logits"]
                tool_ce_val = float(out_t["ce_loss"].item())
                mtp_val = float(out_t["mtp_loss"].item())

                try:
                    rep_ids = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    rep_ids = next(replay_iter)
                rep_ids = rep_ids.to(device)
                out_rep = model.backbone(input_ids=rep_ids, labels=rep_ids)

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
            tot_mtp += mtp_val
            n_st += 1

        v_ce = evaluate_loss(model.backbone, val_loader, device, is_hnet=False)["val_ce"]
        if v_ce < best_val:
            best_val = v_ce
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs) or ep % 4 == 0:
            print(
                f"  [{run_id}] ep {ep:2d}/{epochs} | tool_ce={tot_tool/max(n_st,1):.4f} "
                f"| mtp_loss={tot_mtp/max(n_st,1):.4f} | val_ce={v_ce:.4f} | {time.time()-t0:.1f}s",
                flush=True,
            )
        gpu_guard.check_yield_between_epochs(owner=OWNER, min_free_mb=2048)

    del ref_model
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.to(device).eval()

    mem = compute_model_memory_stats(model)
    cfg = {
        "run_id": run_id,
        "model_name": model_name,
        "fmt": "compact",
        "arch": "gptneo_mtp",
        "vocab_size_requested": target_vocab,
        "vocab_size_actual": tokenizer.vocab_size,
        "num_mtp_heads": 3,
        "mtp_loss_weight": mtp_loss_weight,
        "soft_mtp": soft_mtp,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "replay_weight": replay_weight,
        "kl_weight": kl_weight,
        "replay_only_kl": replay_only_kl,
        "lora_r": 0,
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
    return model, cfg, out_dir


def train_relaxqat_release(
    run_id: str,
    teacher_run_dir: Path,
    train_rows: List[Dict],
    val_rows: List[Dict],
    ts_train: Sequence[str],
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-4,
    batch_size: int = 32,
    replay_weight: float = 0.20,
    rep_kl_weight: float = 0.30,
    tool_kl_weight: float = 0.50,
    mask_synthetic_teacher_kl: bool = True,
    soft_mtp: bool = False,
    seed: int = 42,
    extra_meta: Optional[Dict] = None,
    smoke: bool = False,
    smoke_teacher_model: Optional[MTPGPTNeo] = None,
    smoke_teacher_tok: Optional[PrunedByteBPETokenizer] = None,
    smoke_teacher_cfg: Optional[Dict] = None,
) -> Tuple[MTPGPTNeo, PrunedByteBPETokenizer, Dict, Path]:
    """5-epoch RelaxQAT annealed QAD polish (8b->4b, cosine lam 0->1, exact Q4_0 final 25%)."""
    out_dir = RUNS_DIR / run_id
    if not smoke and (out_dir / "best_model.pt").exists() and (out_dir / "train_config.json").exists():
        print(f"  [Cache Hit] {run_id}", flush=True)
        cfg = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8"))
        mdl, tok, _ = load_mtp_run(out_dir, device)
        return mdl, tok, cfg, out_dir

    set_seed(seed)
    if smoke:
        assert smoke_teacher_model is not None and smoke_teacher_tok is not None and smoke_teacher_cfg is not None
        t_cfg = dict(smoke_teacher_cfg)
        tok = smoke_teacher_tok
        teacher = smoke_teacher_model.to(device)
        bb_clone = _build_gptneo_from_sd(
            t_cfg["model_name"],
            tok,
            {k: v.detach().cpu().clone() for k, v in teacher.backbone.state_dict().items()},
        )
        student = MTPGPTNeo(
            backbone=bb_clone,
            num_mtp_heads=int(t_cfg.get("num_mtp_heads", 3)),
            mtp_loss_weight=float(t_cfg.get("mtp_loss_weight", 0.30)),
            hidden_mult=1,
        ).to(device)
        student.load_state_dict({k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()})
        epochs = 1
        train_rows = train_rows[:128]
    else:
        t_cfg = json.loads((teacher_run_dir / "train_config.json").read_text(encoding="utf-8"))
        out_dir.mkdir(parents=True, exist_ok=True)
        teacher, tok, _ = load_mtp_run(teacher_run_dir, device)
        student, _, _ = load_mtp_run(teacher_run_dir, device)
        tok.save(out_dir / "tokenizer.json")

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    relax_state = RelaxQATState(lam=0.0, qmax=127.0)
    n_wrap = enable_relax_qat(student, state=relax_state, group_size=64)
    print(
        f"\n=== RelaxQAT Polish: {run_id} (seed={seed}, teacher={teacher_run_dir.name}, "
        f"wrapped={n_wrap}, ep={epochs}, lr={lr}, rep_w={replay_weight}, rep_kl={rep_kl_weight}, "
        f"mask_kl={mask_synthetic_teacher_kl}, soft_mtp={soft_mtp}) ===",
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.15)

    best_val = float("inf")
    best_sd = None
    global_step = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        for batch in train_loader:
            prog = float(global_step) / float(max(total_steps - 1, 1))
            relax_state.lam, relax_state.qmax = relax_qat_schedule(prog)

            ii = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            lb = batch["labels"].to(device)
            opt.zero_grad(set_to_none=True)

            out_s = forward_mtp_with_mode(student, ii, am, lb, soft_mtp=soft_mtp)
            loss = out_s["loss"]
            s_logits = out_s["logits"]

            # Soft-logit QAD on tool target tokens from FP32 teacher
            t_mask = lb[:, 1:] != -100
            if mask_synthetic_teacher_kl and "use_kl" in batch:
                kl_rows = batch["use_kl"].to(device).unsqueeze(1)
                t_mask = t_mask & kl_rows
            with torch.no_grad():
                t_logits = teacher.backbone(input_ids=ii, attention_mask=am).logits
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
            out_rep = student.backbone(input_ids=rep_ids, labels=rep_ids)
            with torch.no_grad():
                t_rep_l = teacher.backbone(input_ids=rep_ids).logits
            rep_mask = torch.ones_like(rep_ids[:, 1:], dtype=torch.bool)
            loss = loss + replay_weight * out_rep.loss + rep_kl_weight * qad_kl_loss(
                out_rep.logits[:, :-1, :], t_rep_l[:, :-1, :], rep_mask, temperature=2.0
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

        # Evaluate val_ce under exact hard Q4_0 (lam=1.0, qmax=7.0)
        saved_lam, saved_qmax = relax_state.lam, relax_state.qmax
        relax_state.lam = 1.0
        relax_state.qmax = 7.0
        v_ce = evaluate_loss(student.backbone, val_loader, device, is_hnet=False)["val_ce"]
        if v_ce < best_val:
            best_val = v_ce
            disable_relax_qat(student)
            best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            enable_relax_qat(student, state=relax_state, group_size=64)
        print(
            f"  [{run_id}] RelaxQAT ep {ep}/{epochs} | end(lam={saved_lam:.2f}, qmax={saved_qmax:.1f}) "
            f"| exact-Q4 val_ce={v_ce:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        relax_state.lam, relax_state.qmax = saved_lam, saved_qmax
        gpu_guard.check_yield_between_epochs(owner=OWNER, min_free_mb=2048)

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
        "teacher_run_dir": str(teacher_run_dir),
        "soft_mtp": soft_mtp,
        "qad_mode": "relaxqat",
        "qad_epochs": epochs,
        "qad_lr": lr,
        "qad_replay_weight": replay_weight,
        "qad_rep_kl_weight": rep_kl_weight,
        "qad_tool_kl_weight": tool_kl_weight,
        "mask_synthetic_teacher_kl": mask_synthetic_teacher_kl,
        "qad_rows_count": len(train_rows),
        "seed": seed,
        "best_val_ce": round(best_val, 5),
        "train_time_s": round(time.time() - t0, 1),
        "memory": mem,
    })
    if extra_meta:
        cfg.update(extra_meta)
    if not smoke:
        torch.save(student.state_dict(), out_dir / "best_model.pt")
        (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return student, tok, cfg, out_dir


# ---------------------------------------------------------------------------
# Soft-MTP A/B Verdict & Multi-Seed Summary Aggregation
# ---------------------------------------------------------------------------


def decide_soft_mtp_winner(baseline: Dict, candidate: Dict) -> Dict:
    """Compare SoftMTP_8m_s42 vs cached H5_8m_clean_cad_mtp3_relaxqat transparently."""
    compare_keys = [
        "clean_em_free",
        "clean_em_trie",
        "tool_acc",
        "multi_arg_em",
        "m_un72_trie",
        "synth_noise_em",
        "real_asr_clean_em",
        "real_asr_noisy_em",
        "negation_12",
        "clinc_oos",
        "bpb_int4",
        "mtp_decode_speedup",
    ]
    comparison = {}
    for k in compare_keys:
        b = baseline.get(k)
        c = candidate.get(k)
        delta = round(c - b, 3) if (b is not None and c is not None) else None
        comparison[k] = {"baseline_h5": b, "candidate_softmtp": c, "delta": delta}

    # Composite flagship score (exact same deployment priorities as TinyTools Paper v2):
    # Guardrails: must not collapse Negation (<58%), CLINC OOS (<78%), or BPB (>0.78).
    def score(r: Dict) -> float:
        return (
            2.0 * float(r["clean_em_trie"])
            + 0.6 * float(r["multi_arg_em"])
            + 0.4 * float(r["m_un72_trie"])
            + 0.6 * float(r["real_asr_clean_em"] or 0.0)
            + 0.5 * float(r["negation_12"])
            + 0.5 * float(r["clinc_oos"])
            - 20.0 * max(0.0, float(r["bpb_int4"]) - 0.72)
            + 5.0 * float(r["mtp_decode_speedup"] or 0.0)
        )

    b_score = round(score(baseline), 3)
    c_score = round(score(candidate), 3)
    c_guards_ok = (
        float(candidate["negation_12"]) >= 58.0
        and float(candidate["clinc_oos"]) >= 78.0
        and float(candidate["bpb_int4"]) <= 0.78
        and float(candidate["clean_em_trie"]) >= float(baseline["clean_em_trie"]) - 0.5
    )

    soft_wins = c_guards_ok and (c_score > b_score)
    winner = candidate["id"] if soft_wins else baseline["id"]
    winning_recipe = "h5_soft_mtp3_relaxqat" if soft_wins else "h5_standard_mtp3_relaxqat"
    rationale = (
        f"Composite flagship score: SoftMTP={c_score:.2f} vs H5={b_score:.2f} "
        f"(guards_ok={c_guards_ok}; Clean+Trie {candidate['clean_em_trie']:.2f}% vs {baseline['clean_em_trie']:.2f}%, "
        f"MultiArg {candidate['multi_arg_em']:.1f}% vs {baseline['multi_arg_em']:.1f}%, "
        f"M-Un72 {candidate['m_un72_trie']:.2f}% vs {baseline['m_un72_trie']:.2f}%, "
        f"RealASR {candidate['real_asr_clean_em']:.2f}% vs {baseline['real_asr_clean_em']:.2f}%, "
        f"Neg {candidate['negation_12']:.1f}% vs {baseline['negation_12']:.1f}%, "
        f"OOS {candidate['clinc_oos']:.1f}% vs {baseline['clinc_oos']:.1f}%, "
        f"BPB4 {candidate['bpb_int4']:.3f} vs {baseline['bpb_int4']:.3f}, "
        f"MTP {candidate['mtp_decode_speedup']:.3f}x vs {baseline['mtp_decode_speedup']:.3f}x). "
        f"Winner: {winner}."
    )
    return {
        "baseline_id": baseline["id"],
        "candidate_id": candidate["id"],
        "winner": winner,
        "winning_recipe": winning_recipe,
        "use_soft_mtp_for_8m": soft_wins,
        "baseline_score": b_score,
        "candidate_score": c_score,
        "candidate_guards_ok": c_guards_ok,
        "comparison": comparison,
        "rationale": rationale,
    }


def compute_tier_summary(tier: str, tier_runs: List[Dict], recipe_desc: str, vocab_size: int) -> Dict:
    """Compute mean, sample std (ddof=1), min, max, and best seed across seeds."""
    ordered = sorted(tier_runs, key=lambda r: int(r["seed"]))
    metrics_agg: Dict[str, Dict] = {}
    for m in SUMMARY_METRICS:
        vals = [float(r[m]) for r in ordered if r.get(m) is not None]
        if not vals:
            continue
        mean_v = statistics.mean(vals)
        std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        metrics_agg[m] = {
            "mean": round(mean_v, 3),
            "std": round(std_v, 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
            "values": [round(v, 3) for v in vals],
        }

    # Best seed selected by primary Clean+Trie EM (tie-break by Multi-Arg EM, then lower INT4 BPB)
    best_run = max(
        ordered,
        key=lambda r: (
            float(r.get("clean_em_trie") or 0.0),
            float(r.get("multi_arg_em") or 0.0),
            -float(r.get("bpb_int4") or 99.0),
        ),
    )

    bit_exact_all = [r.get("bit_exact") for r in ordered]
    return {
        "tier": tier,
        "scale": ordered[0]["scale"],
        "params_m": ordered[0]["params_m"],
        "int4_mb": ordered[0]["int4_mb"],
        "vocab_size": vocab_size,
        "recipe": recipe_desc,
        "std_ddof": 1,
        "n_seeds": len(ordered),
        "seeds": [int(r["seed"]) for r in ordered],
        "run_ids": [r["id"] for r in ordered],
        "checkpoint_dirs": {f"s{r['seed']}": r["checkpoint_dir"] for r in ordered},
        "bit_exact_by_seed": {f"s{r['seed']}": r.get("bit_exact") for r in ordered},
        "all_bit_exact": all(x == "582/582" for x in bit_exact_all if x is not None),
        "best_seed": int(best_run["seed"]),
        "best_seed_run_id": best_run["id"],
        "best_checkpoint_dir": best_run["checkpoint_dir"],
        "metrics": metrics_agg,
    }


def _save_payload(
    runs: Dict[str, Dict],
    soft_mtp_ab: Optional[Dict],
    summary: Dict[str, Dict],
) -> None:
    RES_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "owner": OWNER,
        "soft_mtp_ab": soft_mtp_ab,
        "summary": summary,
        "runs": runs,
    }
    RES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="TinyTools Base Release Multi-Seed & Soft-MTP Suite")
    ap.add_argument(
        "--phase",
        choices=["all", "ab", "multiseed"],
        default="all",
        help="Run 'ab' (Soft-MTP A/B only), 'multiseed' (3-seed tiers), or 'all'",
    )
    ap.add_argument(
        "--tiers",
        nargs="+",
        default=["8M", "3M", "1M"],
        choices=["8M", "3M", "1M"],
        help="Subset of tiers to run during multiseed phase",
    )
    ap.add_argument(
        "--flagship8m",
        choices=["auto", "h5", "softmtp"],
        default="auto",
        help="Override 8M flagship recipe selection after A/B test",
    )
    ap.add_argument("--force", action="store_true", help="Re-evaluate even if already in results JSON")
    ap.add_argument("--smoke", action="store_true", help="1-epoch tiny smoke check (does not overwrite JSON)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    runs: Dict[str, Dict] = {}
    soft_mtp_ab: Optional[Dict] = None
    summary: Dict[str, Dict] = {}
    if RES_PATH.exists() and not args.smoke:
        existing = json.loads(RES_PATH.read_text(encoding="utf-8"))
        runs = existing.get("runs", {})
        soft_mtp_ab = existing.get("soft_mtp_ab")
        summary = existing.get("summary", {})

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

    def load_cached_h5_baseline() -> Dict:
        hero_data = json.loads(HERO_RES_PATH.read_text(encoding="utf-8"))
        h5_rec = dict(hero_data["runs"]["H5_8m_clean_cad_mtp3_relaxqat"])
        h5_ckpt = HERO_RUNS_DIR / "H5_8m_clean_cad_mtp3_relaxqat"
        assert (h5_ckpt / "best_model.pt").exists(), f"Missing cached H5 checkpoint: {h5_ckpt}"
        h5_rec["branch"] = "Release-MultiSeed"
        h5_rec["tier"] = "TinyTools-8M"
        h5_rec["seed"] = 42
        h5_rec["soft_mtp"] = False
        h5_rec["checkpoint_dir"] = str(h5_ckpt)
        h5_rec["status"] = "RELEASE_SEED"
        return h5_rec

    def run_8m_pipeline(
        seed: int,
        soft_mtp: bool,
        run_id_prefix: str,
        branch_label: str,
        tier_label: str,
        desc: str,
    ) -> Dict:
        teacher_id = f"{run_id_prefix}_teacher_s{seed}"
        final_id = f"{run_id_prefix}_s{seed}"

        if not args.smoke and not args.force and final_id in runs:
            print(f"  [Already Evaluated] {final_id}", flush=True)
            return runs[final_id]

        teacher_rows = build_hero_joint_train_rows(
            base_train_rows=train_rows,
            seed=seed,
            n_neg=0,
            noise_frac=0.0,
            n_copy_pos=0,
            n_no_arg_anchor=0,
            multi_arg_extra_copies=1,
        )
        qad_rows = build_hero_joint_train_rows(
            base_train_rows=train_rows,
            seed=seed,
            n_neg=260,
            noise_frac=0.0,
            n_copy_pos=180,
            n_no_arg_anchor=100,
            multi_arg_extra_copies=1,
        )

        smoke_teacher = (None, None, None)
        teacher_dir = RUNS_DIR / teacher_id
        if args.smoke or not (teacher_dir / "best_model.pt").exists():
            with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
                sd8, tok8, _ = load_or_build_healed_base(
                    "roneneldan/TinyStories-8M",
                    4096,
                    train_rows,
                    ts_train,
                    ts_dev,
                    special_tokens,
                    device,
                    smoke=args.smoke,
                )
                t_mdl, t_cfg, teacher_dir = train_stage2_release(
                    run_id=teacher_id,
                    model_name="roneneldan/TinyStories-8M",
                    target_vocab=4096,
                    healed_sd=sd8,
                    tokenizer=tok8,
                    train_rows=teacher_rows,
                    val_rows=val_rows,
                    ts_train=ts_train,
                    device=device,
                    seed=seed,
                    epochs=14,
                    lr=3e-4,
                    batch_size=32,
                    replay_weight=0.10,
                    kl_weight=0.05,
                    replay_only_kl=False,
                    mtp_loss_weight=0.30,
                    soft_mtp=soft_mtp,
                    extra_meta={"recipe": f"8m_clean_first_s{seed}_softmtp{int(soft_mtp)}"},
                    smoke=args.smoke,
                )
                if args.smoke:
                    smoke_teacher = (t_mdl.cpu(), tok8, t_cfg)
                else:
                    del t_mdl
                gc.collect()
                torch.cuda.empty_cache()

        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            mdl, tok, cfg, ckpt_dir = train_relaxqat_release(
                run_id=final_id,
                teacher_run_dir=teacher_dir,
                train_rows=qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                mask_synthetic_teacher_kl=True,
                soft_mtp=soft_mtp,
                seed=seed,
                extra_meta={"tier": tier_label},
                smoke=args.smoke,
                smoke_teacher_model=smoke_teacher[0],
                smoke_teacher_tok=smoke_teacher[1],
                smoke_teacher_cfg=smoke_teacher[2],
            )
            rec = evaluate_hero_run(
                final_id,
                branch_label,
                "8M",
                desc,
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
            rec["tier"] = tier_label
            rec["seed"] = seed
            rec["soft_mtp"] = soft_mtp
            rec["checkpoint_dir"] = str(ckpt_dir)
            rec["status"] = "RELEASE_SEED"
            del mdl
            if smoke_teacher[0] is not None:
                del smoke_teacher
            gc.collect()
            torch.cuda.empty_cache()

        if not args.smoke:
            runs[final_id] = rec
            _save_payload(runs, soft_mtp_ab, summary)
        return rec

    def run_3m_pipeline(seed: int, soft_mtp: bool = False) -> Dict:
        teacher_id = f"TinyTools3M_teacher_s{seed}"
        final_id = f"TinyTools3M_relaxqat_s{seed}"

        if not args.smoke and not args.force and final_id in runs:
            print(f"  [Already Evaluated] {final_id}", flush=True)
            return runs[final_id]

        teacher_rows = build_hero_joint_train_rows(
            base_train_rows=train_rows,
            seed=seed,
            n_neg=0,
            noise_frac=0.0,
            n_copy_pos=0,
            n_no_arg_anchor=0,
            multi_arg_extra_copies=1,
        )
        # Light CAD negation + light CopyAug for 3M capacity (2.31M params, 1.17 MB INT4)
        qad_rows = build_hero_joint_train_rows(
            base_train_rows=train_rows,
            seed=seed,
            n_neg=200,
            noise_frac=0.0,
            n_copy_pos=140,
            n_no_arg_anchor=80,
            multi_arg_extra_copies=1,
        )

        smoke_teacher = (None, None, None)
        teacher_dir = RUNS_DIR / teacher_id
        if args.smoke or not (teacher_dir / "best_model.pt").exists():
            with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
                sd3, tok3, _ = load_or_build_healed_base(
                    "roneneldan/TinyStories-3M",
                    2048,
                    train_rows,
                    ts_train,
                    ts_dev,
                    special_tokens,
                    device,
                    smoke=args.smoke,
                )
                t_mdl, t_cfg, teacher_dir = train_stage2_release(
                    run_id=teacher_id,
                    model_name="roneneldan/TinyStories-3M",
                    target_vocab=2048,
                    healed_sd=sd3,
                    tokenizer=tok3,
                    train_rows=teacher_rows,
                    val_rows=val_rows,
                    ts_train=ts_train,
                    device=device,
                    seed=seed,
                    epochs=16,
                    lr=3e-4,
                    batch_size=32,
                    replay_weight=0.15,
                    kl_weight=0.10,
                    replay_only_kl=False,
                    mtp_loss_weight=0.30,
                    soft_mtp=soft_mtp,
                    extra_meta={"recipe": f"3m_clean_first_a015_b010_marg2x_s{seed}"},
                    smoke=args.smoke,
                )
                if args.smoke:
                    smoke_teacher = (t_mdl.cpu(), tok3, t_cfg)
                else:
                    del t_mdl
                gc.collect()
                torch.cuda.empty_cache()

        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            mdl, tok, cfg, ckpt_dir = train_relaxqat_release(
                run_id=final_id,
                teacher_run_dir=teacher_dir,
                train_rows=qad_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.20,
                rep_kl_weight=0.30,
                tool_kl_weight=0.50,
                mask_synthetic_teacher_kl=True,
                soft_mtp=soft_mtp,
                seed=seed,
                extra_meta={"tier": "TinyTools-3M"},
                smoke=args.smoke,
                smoke_teacher_model=smoke_teacher[0],
                smoke_teacher_tok=smoke_teacher[1],
                smoke_teacher_cfg=smoke_teacher[2],
            )
            rec = evaluate_hero_run(
                final_id,
                "Release-MultiSeed",
                "3M",
                f"3M 2k Clean-First (a=0.15, b=0.10, 2x Multi-Arg) + MTP-3 + 5-ep Masked-KL RelaxQAT (light CAD) [s{seed}]",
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
            rec["tier"] = "TinyTools-3M"
            rec["seed"] = seed
            rec["soft_mtp"] = soft_mtp
            rec["checkpoint_dir"] = str(ckpt_dir)
            rec["status"] = "RELEASE_SEED"
            del mdl
            if smoke_teacher[0] is not None:
                del smoke_teacher
            gc.collect()
            torch.cuda.empty_cache()

        if not args.smoke:
            runs[final_id] = rec
            _save_payload(runs, soft_mtp_ab, summary)
        return rec

    def run_1m_pipeline(seed: int, soft_mtp: bool = False) -> Dict:
        teacher_id = f"TinyTools1M_teacher_s{seed}"
        final_id = f"TinyTools1M_relaxqat_s{seed}"

        if not args.smoke and not args.force and final_id in runs:
            print(f"  [Already Evaluated] {final_id}", flush=True)
            return runs[final_id]

        # For s42 with standard MTP, reuse the exact cached Branch A1 1M teacher (read-only)!
        cached_a1_s42 = BRANCH_A_RUNS_DIR / "A1_1m_stage2_mtp3_v2048_s42"
        smoke_teacher = (None, None, None)
        if not args.smoke and not soft_mtp and seed == 42 and (cached_a1_s42 / "best_model.pt").exists():
            teacher_dir = cached_a1_s42
            print(f"  [Reuse Cached Teacher] {teacher_dir.name} for {final_id}", flush=True)
        else:
            teacher_dir = RUNS_DIR / teacher_id
            if args.smoke or not (teacher_dir / "best_model.pt").exists():
                with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
                    sd1, tok1, _ = load_or_build_healed_base(
                        "roneneldan/TinyStories-1M",
                        2048,
                        train_rows,
                        ts_train,
                        ts_dev,
                        special_tokens,
                        device,
                        smoke=args.smoke,
                    )
                    t_mdl, t_cfg, teacher_dir = train_stage2_release(
                        run_id=teacher_id,
                        model_name="roneneldan/TinyStories-1M",
                        target_vocab=2048,
                        healed_sd=sd1,
                        tokenizer=tok1,
                        train_rows=train_rows,
                        val_rows=val_rows,
                        ts_train=ts_train,
                        device=device,
                        seed=seed,
                        epochs=18,
                        lr=5e-4,
                        batch_size=32,
                        replay_weight=0.25,
                        kl_weight=0.20,
                        replay_only_kl=False,
                        mtp_loss_weight=0.30,
                        soft_mtp=soft_mtp,
                        extra_meta={"recipe": f"1m_stage2_a025_b020_mtp3_s{seed}"},
                        smoke=args.smoke,
                    )
                    if args.smoke:
                        smoke_teacher = (t_mdl.cpu(), tok1, t_cfg)
                    else:
                        del t_mdl
                    gc.collect()
                    torch.cuda.empty_cache()

        with gpu_guard.polite_gpu_slot(owner=OWNER, min_free_mb=4096):
            mdl, tok, cfg, ckpt_dir = train_relaxqat_release(
                run_id=final_id,
                teacher_run_dir=teacher_dir,
                train_rows=train_rows,
                val_rows=val_rows,
                ts_train=ts_train,
                device=device,
                epochs=5,
                lr=1e-4,
                batch_size=32,
                replay_weight=0.25,
                rep_kl_weight=0.35,
                tool_kl_weight=0.50,
                mask_synthetic_teacher_kl=False,
                soft_mtp=soft_mtp,
                seed=seed,
                extra_meta={"tier": "TinyTools-1M"},
                smoke=args.smoke,
                smoke_teacher_model=smoke_teacher[0],
                smoke_teacher_tok=smoke_teacher[1],
                smoke_teacher_cfg=smoke_teacher[2],
            )
            rec = evaluate_hero_run(
                final_id,
                "Release-MultiSeed",
                "1M",
                f"1M 2k Stage-2 (a=0.25, b=0.20) + MTP-3 + 5-ep RelaxQAT [s{seed}]",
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
            rec["tier"] = "TinyTools-1M"
            rec["seed"] = seed
            rec["soft_mtp"] = soft_mtp
            rec["checkpoint_dir"] = str(ckpt_dir)
            rec["status"] = "RELEASE_SEED"
            del mdl
            if smoke_teacher[0] is not None:
                del smoke_teacher
            gc.collect()
            torch.cuda.empty_cache()

        if not args.smoke:
            runs[final_id] = rec
            _save_payload(runs, soft_mtp_ab, summary)
        return rec

    # ==================================================================
    # PHASE 1: Soft-MTP A/B Test on 8M s42
    # ==================================================================
    if args.phase in ("all", "ab"):
        print("\n" + "=" * 72, flush=True)
        print("PHASE 1: Soft-MTP (arXiv:2610.38331) A/B Test on 8M s42", flush=True)
        print("=" * 72, flush=True)

        h5_baseline = load_cached_h5_baseline()
        soft_rec = run_8m_pipeline(
            seed=42,
            soft_mtp=True,
            run_id_prefix="SoftMTP_8m",
            branch_label="SoftMTP-AB",
            tier_label="TinyTools-8M",
            desc="8M Clean-First Teacher + Soft-MTP (arXiv:2610.38331) + Masked-KL CAD/CopyAug + 5-ep RelaxQAT [s42]",
        )
        ab_result = decide_soft_mtp_winner(h5_baseline, soft_rec)
        print("\n[Soft-MTP A/B Verdict]", flush=True)
        print(f"  {ab_result['rationale']}", flush=True)

        if not args.smoke:
            soft_mtp_ab = ab_result
            if not ab_result["use_soft_mtp_for_8m"]:
                # Ensure H5 baseline is stored cleanly as the s42 release run
                runs["TinyTools8M_relaxqat_s42"] = dict(h5_baseline, id="TinyTools8M_relaxqat_s42")
            else:
                runs["SoftMTP_8m_s42"]["branch"] = "Release-MultiSeed"
            _save_payload(runs, soft_mtp_ab, summary)

        if args.smoke:
            # Also exercise 3M and 1M smoke paths cleanly
            run_3m_pipeline(seed=42, soft_mtp=False)
            run_1m_pipeline(seed=42, soft_mtp=False)
            print("\n=== Smoke Test Complete ===", flush=True)
            return

    if args.phase == "ab":
        print("\n=== Phase 1 (Soft-MTP A/B) Complete ===", flush=True)
        return

    # ==================================================================
    # PHASE 2: 3-Seed Validation (s42, s43, s44) Across All 3 Tiers
    # ==================================================================
    print("\n" + "=" * 72, flush=True)
    print("PHASE 2: 3-Seed Release Validation (s42, s43, s44)", flush=True)
    print("=" * 72, flush=True)

    # Determine winning 8M flagship mode
    if args.flagship8m == "softmtp":
        use_soft_8m = True
    elif args.flagship8m == "h5":
        use_soft_8m = False
    else:
        use_soft_8m = bool(soft_mtp_ab and soft_mtp_ab.get("use_soft_mtp_for_8m", False))

    print(
        f"[Flagship 8M Mode] soft_mtp={use_soft_8m} "
        f"(arg={args.flagship8m}, ab_winner={soft_mtp_ab['winner'] if soft_mtp_ab else 'N/A'})",
        flush=True,
    )

    # --- Tier 1: TinyTools-8M (4.40 MB INT4, v4096, MTP-3, RelaxQAT) ---
    if "8M" in args.tiers:
        runs_8m: List[Dict] = []
        if use_soft_8m:
            # Reuse SoftMTP_8m_s42 from Phase 1, then run s43 & s44
            for s in SEEDS:
                r = run_8m_pipeline(
                    seed=s,
                    soft_mtp=True,
                    run_id_prefix="SoftMTP_8m",
                    branch_label="Release-MultiSeed",
                    tier_label="TinyTools-8M",
                    desc=f"8M 4k Clean-First + Soft-MTP-3 + Masked-KL CAD/CopyAug + 5-ep RelaxQAT [s{s}]",
                )
                r["branch"] = "Release-MultiSeed"
                runs[r["id"]] = r
                runs_8m.append(r)
            recipe_8m = "Clean-First Stage-2 (a=0.10, b=0.05, 2x Multi-Arg, Soft-MTP-3) -> 5-ep Masked-KL RelaxQAT (CAD+CopyAug)"
        else:
            # Reuse cached H5 s42, then run s43 & s44 with identical H5 recipe
            h5_s42 = load_cached_h5_baseline()
            h5_s42["id"] = "TinyTools8M_relaxqat_s42"
            runs["TinyTools8M_relaxqat_s42"] = h5_s42
            runs_8m.append(h5_s42)
            _save_payload(runs, soft_mtp_ab, summary)
            for s in [43, 44]:
                r = run_8m_pipeline(
                    seed=s,
                    soft_mtp=False,
                    run_id_prefix="TinyTools8M_relaxqat",
                    branch_label="Release-MultiSeed",
                    tier_label="TinyTools-8M",
                    desc=f"8M 4k Clean-First (a=0.10, b=0.05, 2x Multi-Arg) + MTP-3 + 5-ep Masked-KL RelaxQAT (CAD+CopyAug) [s{s}]",
                )
                runs_8m.append(r)
            recipe_8m = "Clean-First Stage-2 (a=0.10, b=0.05, 2x Multi-Arg, MTP-3) -> 5-ep Masked-KL RelaxQAT (CAD+CopyAug)"

        summary["TinyTools-8M"] = compute_tier_summary("TinyTools-8M", runs_8m, recipe_8m, vocab_size=4096)
        _save_payload(runs, soft_mtp_ab, summary)

    # --- Tier 2: TinyTools-3M (1.17 MB INT4, v2048, MTP-3, RelaxQAT) ---
    if "3M" in args.tiers:
        runs_3m: List[Dict] = []
        for s in SEEDS:
            r = run_3m_pipeline(seed=s, soft_mtp=use_soft_8m)
            runs_3m.append(r)
        recipe_3m = (
            f"Clean-First Stage-2 (a=0.15, b=0.10, 2x Multi-Arg, {'Soft-MTP-3' if use_soft_8m else 'MTP-3'}) "
            f"-> 5-ep Masked-KL RelaxQAT (light CAD+CopyAug)"
        )
        summary["TinyTools-3M"] = compute_tier_summary("TinyTools-3M", runs_3m, recipe_3m, vocab_size=2048)
        _save_payload(runs, soft_mtp_ab, summary)

    # --- Tier 3: TinyTools-1M (0.36 MB INT4, v2048, MTP-3, RelaxQAT) ---
    if "1M" in args.tiers:
        runs_1m: List[Dict] = []
        for s in SEEDS:
            r = run_1m_pipeline(seed=s, soft_mtp=use_soft_8m)
            runs_1m.append(r)
        recipe_1m = (
            f"Stage-2 (a=0.25, b=0.20, {'Soft-MTP-3' if use_soft_8m else 'MTP-3'}) "
            f"-> 5-ep RelaxQAT"
        )
        summary["TinyTools-1M"] = compute_tier_summary("TinyTools-1M", runs_1m, recipe_1m, vocab_size=2048)
        _save_payload(runs, soft_mtp_ab, summary)

    # Print final summary table
    print("\n" + "=" * 72, flush=True)
    print("FINAL 3-SEED RELEASE SUMMARY (mean ± std across s42, s43, s44)", flush=True)
    print("=" * 72, flush=True)
    for tier in ("TinyTools-8M", "TinyTools-3M", "TinyTools-1M"):
        if tier not in summary:
            continue
        s = summary[tier]
        m = s["metrics"]
        print(
            f"{tier:13s} ({s['int4_mb']:.2f}MB) | "
            f"ClnT={m['clean_em_trie']['mean']:.2f}±{m['clean_em_trie']['std']:.2f}% | "
            f"Free={m['clean_em_free']['mean']:.2f}±{m['clean_em_free']['std']:.2f}% | "
            f"Tool={m['tool_acc']['mean']:.2f}±{m['tool_acc']['std']:.2f}% | "
            f"MArg={m['multi_arg_em']['mean']:.2f}±{m['multi_arg_em']['std']:.2f}% | "
            f"Un72={m['m_un72_trie']['mean']:.2f}±{m['m_un72_trie']['std']:.2f}% | "
            f"RealASR={m['real_asr_clean_em']['mean']:.2f}±{m['real_asr_clean_em']['std']:.2f}% | "
            f"Neg={m['negation_12']['mean']:.2f}±{m['negation_12']['std']:.2f}% | "
            f"OOS={m['clinc_oos']['mean']:.2f}±{m['clinc_oos']['std']:.2f}% | "
            f"BPB4={m['bpb_int4']['mean']:.3f}±{m['bpb_int4']['std']:.3f} | "
            f"MTP={m['mtp_decode_speedup']['mean']:.3f}±{m['mtp_decode_speedup']['std']:.3f}x | "
            f"best={s['best_seed_run_id']}",
            flush=True,
        )
    print("\n=== Base Release Multi-Seed Suite Complete ===", flush=True)


if __name__ == "__main__":
    main()
