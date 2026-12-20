"""Train and benchmark DeepSeek-V3-style Sequential Multi-Token Prediction (MTP-3)
for TinyTools on ESP32-S3-sized models (TinyStories-8M 4k & TinyStories-1M 2k).

Tests four regimes:
  1. 8M Compact 4k + Joint MTP-3 (standard SFT)
  2. 8M Compact 4k + CopyAug + Joint MTP-3
  3. 8M Compact 4k + CopyAug (FROZEN backbone) + MTP-3 adapter (0.0% accuracy drift)
  4. 1M Compact 2k + Joint MTP-3 (0.37 MB INT4 total!)

Evaluates full Q4_0 INT4 quantized models (backbone + MTP heads), verifies 100.0%
bit-for-bit exactness of lossless self-speculative decoding vs. standard 1-token
greedy decoding, compares against a 0-parameter Trie-Forced-Only lookahead control,
and reports accuracy, per-depth acceptance rates, forward-pass reduction, and
honest ESP32-S3 PSRAM weight-read reduction.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import apply_simulated_weight_quantization, load_jsonl, load_trained_run
from mtp_model import (
    MTPGPTNeo,
    generate_speculative_mtp,
    generate_standard_single,
    generate_trie_forced_only,
)
from tool_schema import classify_error, parse_prediction, score_prediction
from train_sft import (
    ToolSFTDataset,
    build_copy_augmentation_rows,
    make_collate_fn,
    row_prompt_and_target,
    set_seed,
)
from vocab_prune import (
    PrunedByteBPETokenizer,
    adapt_gptneo_vocab,
    build_pruned_tokenizer_and_mapping,
    compute_model_memory_stats,
    verify_tokenizer_roundtrip,
)


@torch.no_grad()
def eval_val_loss(model: MTPGPTNeo, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    tot_ce = 0.0
    tot_mtp = 0.0
    tot_toks = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        n_valid = int((labels[:, 1:] != -100).sum().item())
        if n_valid == 0:
            continue
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        tot_ce += float(out["ce_loss"].item()) * n_valid
        tot_mtp += float(out["mtp_loss"].item()) * n_valid
        tot_toks += n_valid
    return {
        "val_ce": tot_ce / max(tot_toks, 1),
        "val_mtp": tot_mtp / max(tot_toks, 1),
    }


def train_mtp_run(
    run_id: str,
    model_name: str,
    vocab_size: int,
    epochs: int,
    lr: float,
    seed: int,
    augment_copy: bool,
    freeze_backbone_from: Optional[Path] = None,
    num_mtp_heads: int = 3,
    mtp_loss_weight: float = 0.3,
    data_dir: Path = Path("data"),
    runs_dir: Path = Path("runs"),
) -> Path:
    out_dir = runs_dir / run_id
    if (out_dir / "best_model.pt").exists() and (out_dir / "train_config.json").exists():
        print(f"[SKIP] {run_id} already trained.")
        return out_dir

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_train_rows = load_jsonl(data_dir / "train.jsonl")
    train_rows = list(base_train_rows)
    val_rows = load_jsonl(data_dir / "val.jsonl")
    meta = json.loads((data_dir / "schema_meta.json").read_text(encoding="utf-8"))
    special_tokens = list(meta["special_tokens"])

    if augment_copy:
        copy_aug = build_copy_augmentation_rows(base_train_rows, seed=seed)
        train_rows = train_rows + copy_aug
        random.Random(seed + 2026).shuffle(train_rows)
        print(f"  [CopyAug] +{len(copy_aug)} rows -> total train={len(train_rows)}")

    if freeze_backbone_from is not None:
        backbone, tokenizer, _ = load_trained_run(freeze_backbone_from, device)
        tokenizer.save(out_dir / "tokenizer.json")
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.eval()
    else:
        train_texts = [p + t for p, t in (row_prompt_and_target(r, "compact") for r in base_train_rows)]
        tokenizer, old_to_new_id, special_init_old_ids = build_pruned_tokenizer_and_mapping(
            base_model_name=model_name,
            train_texts=train_texts,
            target_base_vocab=vocab_size,
            special_tokens=special_tokens,
        )
        val_texts = [p + t for p, t in (row_prompt_and_target(r, "compact") for r in val_rows[:100])]
        verify_tokenizer_roundtrip(tokenizer, train_texts[:300] + val_texts)
        tokenizer.save(out_dir / "tokenizer.json")

        base_model = AutoModelForCausalLM.from_pretrained(model_name)
        backbone = adapt_gptneo_vocab(base_model, tokenizer, old_to_new_id, special_init_old_ids)

    backbone_mem = compute_model_memory_stats(backbone)
    model = MTPGPTNeo(
        backbone=backbone,
        num_mtp_heads=num_mtp_heads,
        mtp_loss_weight=1.0 if freeze_backbone_from is not None else mtp_loss_weight,
        hidden_mult=1,
    ).to(device)
    full_mem = compute_model_memory_stats(model)
    head_mem = compute_model_memory_stats(model.mtp_heads[0])

    print(f"\n=== Training MTP Run: {run_id} ===")
    print(
        f"  Backbone: {backbone_mem['total_params']:,} params ({backbone_mem['int4_mb']} MB INT4) | "
        f"MTP-{num_mtp_heads}: +{full_mem['total_params'] - backbone_mem['total_params']:,} params "
        f"(+{round(full_mem['int4_mb'] - backbone_mem['int4_mb'], 3)} MB INT4, "
        f"1 head={head_mem['int4_mb']} MB) | Total={full_mem['int4_mb']} MB INT4"
    )

    train_ds = ToolSFTDataset(train_rows, tokenizer, "compact", max_len=384)
    val_ds = ToolSFTDataset(val_rows, tokenizer, "compact", max_len=384)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = int(total_steps * 0.08)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_score = float("inf")
    t0 = time.time()
    history: List[Dict] = []

    for ep in range(1, epochs + 1):
        if freeze_backbone_from is not None:
            model.backbone.eval()
            model.mtp_heads.train()
        else:
            model.train()

        ep_ce = 0.0
        ep_mtp = 0.0
        n_steps = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out["mtp_loss"] if freeze_backbone_from is not None else out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            ep_ce += float(out["ce_loss"].item())
            ep_mtp += float(out["mtp_loss"].item())
            n_steps += 1

        val_m = eval_val_loss(model, val_loader, device)
        sel_metric = val_m["val_mtp"] if freeze_backbone_from is not None else val_m["val_ce"]
        improved = sel_metric < best_score
        if improved:
            best_score = sel_metric
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        rec = {
            "epoch": ep,
            "train_ce": round(ep_ce / max(n_steps, 1), 4),
            "train_mtp": round(ep_mtp / max(n_steps, 1), 4),
            "val_ce": round(val_m["val_ce"], 4),
            "val_mtp": round(val_m["val_mtp"], 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        mark = " *" if improved else ""
        if ep in (1, 5, 10, 15, epochs) or improved:
            print(
                f"  Ep {ep:2d}/{epochs} | tr_ce={rec['train_ce']:.4f} tr_mtp={rec['train_mtp']:.4f} | "
                f"va_ce={rec['val_ce']:.4f} va_mtp={rec['val_mtp']:.4f} | {rec['elapsed_s']:.1f}s{mark}"
            )

    cfg = {
        "run_id": run_id,
        "model_name": model_name,
        "fmt": "compact",
        "arch": "gptneo_mtp",
        "vocab_size_requested": vocab_size,
        "vocab_size_actual": tokenizer.vocab_size,
        "num_mtp_heads": num_mtp_heads,
        "mtp_loss_weight": mtp_loss_weight,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "augment_copy": augment_copy,
        "freeze_backbone_from": str(freeze_backbone_from) if freeze_backbone_from else None,
        "backbone_memory": backbone_mem,
        "one_head_memory": head_mem,
        "full_memory": full_mem,
        "total_train_time_s": round(time.time() - t0, 1),
    }
    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return out_dir


def load_mtp_run(run_dir: Path, device: torch.device) -> Tuple[MTPGPTNeo, PrunedByteBPETokenizer, Dict]:
    cfg = json.loads((run_dir / "train_config.json").read_text(encoding="utf-8"))
    tok = PrunedByteBPETokenizer.load(run_dir / "tokenizer.json")
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name"])
    d_model = base.transformer.wte.weight.shape[1]
    base.transformer.wte = torch.nn.Embedding(tok.vocab_size, d_model)
    base.lm_head = torch.nn.Linear(d_model, tok.vocab_size, bias=False)
    base.config.vocab_size = tok.vocab_size
    base.config.eos_token_id = tok.eos_token_id
    base.config.pad_token_id = tok.pad_token_id
    base.tie_weights()

    model = MTPGPTNeo(
        backbone=base,
        num_mtp_heads=cfg["num_mtp_heads"],
        mtp_loss_weight=cfg["mtp_loss_weight"],
        hidden_mult=1,
    )
    state = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, tok, cfg


def score_predictions(
    rows: List[Dict],
    gen_seqs: List[List[int]],
    tokenizer: PrunedByteBPETokenizer,
    unseen_ids: Optional[set] = None,
    seen_slot_ids: Optional[set] = None,
) -> Dict:
    eos_id = tokenizer.eos_token_id
    slice_scores: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    errors: Counter = Counter()
    unseen_hits = []
    seen_hits = []

    for row, gids in zip(rows, gen_seqs):
        if eos_id in gids:
            gids = gids[: gids.index(eos_id)]
        pred_text = tokenizer.decode(gids, skip_eos=True)
        parsed = parse_prediction(pred_text, "compact")
        sc = score_prediction(parsed, row["tool"], row["args"])
        err = classify_error(parsed, row["tool"], row["args"])
        errors[err] += 1
        slice_scores["overall"].append(sc)
        slice_scores[row["slice"]].append(sc)
        if unseen_ids is not None and row["id"] in unseen_ids:
            unseen_hits.append(sc["exact_match"])
        if seen_slot_ids is not None and row["id"] in seen_slot_ids:
            seen_hits.append(sc["exact_match"])

    def agg(items: List[Dict[str, float]]) -> Dict[str, float]:
        if not items:
            return {}
        return {k: round(100.0 * float(np.mean([x[k] for x in items])), 2) for k in items[0].keys()}

    res = {
        "overall": agg(slice_scores["overall"]),
        "by_slice": {s: agg(lst) for s, lst in sorted(slice_scores.items()) if s != "overall"},
        "error_taxonomy": dict(errors),
    }
    if unseen_ids is not None:
        res["m_unseen_em"] = round(100.0 * float(np.mean(unseen_hits)), 2) if unseen_hits else 0.0
    if seen_slot_ids is not None:
        res["seen_slot_em"] = round(100.0 * float(np.mean(seen_hits)), 2) if seen_hits else 0.0
    return res


def benchmark_mtp_run(
    run_dir: Path,
    test_clean: List[Dict],
    test_asr: List[Dict],
    clinc_rows: List[Dict],
    curated_rows: List[Dict],
    unseen_ids: set,
    seen_slot_ids: set,
    device: torch.device,
) -> Dict:
    model_fp, tok, cfg = load_mtp_run(run_dir, device)
    model_q4 = apply_simulated_weight_quantization(model_fp, "int4").to(device)
    model_q4.eval()

    w_bb_mb = float(cfg["backbone_memory"]["int4_mb"])
    w_hd_mb = float(cfg["one_head_memory"]["int4_mb"])
    D = int(cfg["num_mtp_heads"])

    def run_spec_eval(rows: List[Dict], use_trie: bool, verify_exact: bool = False) -> Tuple[List[List[int]], Dict]:
        seqs: List[List[int]] = []
        std_passes_list: List[int] = []
        mtp_passes_list: List[int] = []
        verify_passes_list: List[int] = []
        draft_calls_list: List[int] = []
        prop_k = [0] * D
        acc_k = [0] * D
        toks_per_v: List[int] = []
        by_slice_passes: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

        exact_matches_with_std = 0
        t_start = time.perf_counter()

        for row in rows:
            st = generate_speculative_mtp(model_q4, tok, row, max_new_tokens=48, device=device, use_trie=use_trie)
            seqs.append(st.gen_ids)
            std_p = len(st.gen_ids)
            std_passes_list.append(std_p)
            mtp_passes_list.append(st.total_main_passes)
            verify_passes_list.append(st.verify_passes)
            draft_calls_list.append(st.draft_calls)
            toks_per_v.extend(st.tokens_per_verify)
            by_slice_passes[row["slice"]].append((std_p, st.total_main_passes))
            for k in range(D):
                prop_k[k] += st.drafts_proposed_by_k[k]
                acc_k[k] += st.drafts_accepted_by_k[k]

        elapsed_spec = time.perf_counter() - t_start

        # Verify 100.0% bit-for-bit exactness against standard 1-token decoding
        elapsed_std = 0.0
        if verify_exact:
            t_s0 = time.perf_counter()
            for row, spec_ids in zip(rows, seqs):
                std_ids, _ = generate_standard_single(
                    model_q4.backbone, tok, row, max_new_tokens=48, device=device, use_trie=use_trie
                )
                if std_ids == spec_ids:
                    exact_matches_with_std += 1
                else:
                    raise AssertionError(
                        f"MISMATCH on {row['id']} (use_trie={use_trie}):\n"
                        f"  std : {std_ids} ({tok.decode(std_ids)})\n"
                        f"  spec: {spec_ids} ({tok.decode(spec_ids)})"
                    )
            elapsed_std = time.perf_counter() - t_s0

        tot_std_passes = sum(std_passes_list)
        tot_mtp_passes = sum(mtp_passes_list)
        tot_std_decode = sum(max(p - 1, 0) for p in std_passes_list)
        tot_mtp_verify = sum(verify_passes_list)
        tot_draft_calls = sum(draft_calls_list)

        # Honest ESP32-S3 PSRAM weight-read accounting (MB read per command)
        std_psram_mb = (tot_std_passes / len(rows)) * w_bb_mb
        mtp_psram_mb = (tot_mtp_passes / len(rows)) * w_bb_mb + (tot_draft_calls / len(rows)) * w_hd_mb
        # Also if tiny MTP heads (~0.13-0.39 MB) are pinned in ESP32-S3's 512 KB internal SRAM:
        mtp_psram_sram_pinned_mb = (tot_mtp_passes / len(rows)) * w_bb_mb

        slice_speedups = {}
        for sl, pairs in sorted(by_slice_passes.items()):
            sp = sum(a for a, _ in pairs)
            mp = sum(b for _, b in pairs)
            slice_speedups[sl] = {
                "avg_tokens": round(sp / len(pairs), 2),
                "avg_mtp_passes": round(mp / len(pairs), 2),
                "pass_speedup": round(sp / max(mp, 1), 3),
            }

        eff = {
            "avg_output_tokens": round(tot_std_passes / len(rows), 2),
            "avg_mtp_total_passes": round(tot_mtp_passes / len(rows), 2),
            "avg_verify_passes": round(tot_mtp_verify / len(rows), 2),
            "avg_draft_calls": round(tot_draft_calls / len(rows), 2),
            "total_pass_speedup": round(tot_std_passes / max(tot_mtp_passes, 1), 3),
            "decode_only_speedup": round(tot_std_decode / max(tot_mtp_verify, 1), 3),
            "mean_tokens_per_verify": round(float(np.mean(toks_per_v)), 3) if toks_per_v else 0.0,
            "accept_rate_by_k_pct": [
                round(100.0 * acc_k[k] / max(prop_k[k], 1), 1) for k in range(D)
            ],
            "std_psram_mb_per_cmd": round(std_psram_mb, 2),
            "mtp_psram_mb_per_cmd": round(mtp_psram_mb, 2),
            "psram_traffic_speedup": round(std_psram_mb / max(mtp_psram_mb, 1e-6), 3),
            "psram_speedup_heads_in_sram": round(std_psram_mb / max(mtp_psram_sram_pinned_mb, 1e-6), 3),
            "gpu_ms_per_cmd_spec": round(1000.0 * elapsed_spec / len(rows), 2),
            "gpu_ms_per_cmd_std": round(1000.0 * elapsed_std / len(rows), 2) if verify_exact else None,
            "bit_exact_verified": f"{exact_matches_with_std}/{len(rows)}" if verify_exact else None,
            "by_slice_speedup": slice_speedups,
        }
        return seqs, eff

    # 1. Clean test: Unconstrained MTP-3 (with bit-exact verification!)
    clean_un_seqs, clean_un_eff = run_spec_eval(test_clean, use_trie=False, verify_exact=True)
    clean_un_acc = score_predictions(test_clean, clean_un_seqs, tok, unseen_ids, seen_slot_ids)

    # 2. Clean test: Trie-Guided MTP-3 (+SpanTrie, with bit-exact verification!)
    clean_tr_seqs, clean_tr_eff = run_spec_eval(test_clean, use_trie=True, verify_exact=True)
    clean_tr_acc = score_predictions(test_clean, clean_tr_seqs, tok, unseen_ids, seen_slot_ids)

    # 3. Zero-parameter control: Trie-Forced-Only lookahead (no MTP weights) on test_clean
    tf_passes = 0
    tf_toks = 0
    for row, tr_ref in zip(test_clean, clean_tr_seqs):
        gids, p = generate_trie_forced_only(model_q4.backbone, tok, row, max_new_tokens=48, device=device)
        assert gids == tr_ref, f"Trie-forced mismatch on {row['id']}"
        tf_passes += p
        tf_toks += len(gids)
    trie_forced_ctrl = {
        "avg_tokens": round(tf_toks / len(test_clean), 2),
        "avg_passes": round(tf_passes / len(test_clean), 2),
        "total_pass_speedup": round(tf_toks / max(tf_passes, 1), 3),
        "decode_only_speedup": round((tf_toks - len(test_clean)) / max(tf_passes - len(test_clean), 1), 3),
    }

    # 4. ASR, CLINC OOS, Curated Edge Challenge (both unconstrained & +SpanTrie)
    asr_un_seqs, _ = run_spec_eval(test_asr, use_trie=False, verify_exact=False)
    asr_tr_seqs, _ = run_spec_eval(test_asr, use_trie=True, verify_exact=False)
    clinc_tr_seqs, clinc_tr_eff = run_spec_eval(clinc_rows, use_trie=True, verify_exact=False)
    cur_un_seqs, _ = run_spec_eval(curated_rows, use_trie=False, verify_exact=False)
    cur_tr_seqs, cur_tr_eff = run_spec_eval(curated_rows, use_trie=True, verify_exact=False)

    asr_un_acc = score_predictions(test_asr, asr_un_seqs, tok)
    asr_tr_acc = score_predictions(test_asr, asr_tr_seqs, tok)
    clinc_tr_acc = score_predictions(clinc_rows, clinc_tr_seqs, tok)
    cur_un_acc = score_predictions(curated_rows, cur_un_seqs, tok)
    cur_tr_acc = score_predictions(curated_rows, cur_tr_seqs, tok)

    return {
        "run_id": cfg["run_id"],
        "backbone_int4_mb": w_bb_mb,
        "mtp_total_int4_mb": float(cfg["full_memory"]["int4_mb"]),
        "mtp_overhead_int4_mb": round(float(cfg["full_memory"]["int4_mb"]) - w_bb_mb, 3),
        "clean_unconstrained": {"accuracy": clean_un_acc, "efficiency": clean_un_eff},
        "clean_spantrie": {"accuracy": clean_tr_acc, "efficiency": clean_tr_eff},
        "trie_forced_only_control": trie_forced_ctrl,
        "asr_unconstrained_em": asr_un_acc["overall"]["exact_match"],
        "asr_spantrie_em": asr_tr_acc["overall"]["exact_match"],
        "clinc_oos_em": clinc_tr_acc["overall"]["exact_match"],
        "clinc_spantrie_pass_speedup": clinc_tr_eff["total_pass_speedup"],
        "curated_unconstrained_unseen_em": cur_un_acc["by_slice"]["unseen_entities"]["exact_match"],
        "curated_spantrie_unseen_em": cur_tr_acc["by_slice"]["unseen_entities"]["exact_match"],
        "curated_spantrie_pass_speedup": cur_tr_eff["total_pass_speedup"],
    }


def main() -> None:
    t0 = time.time()
    data_dir = Path("data")
    runs_dir = Path("runs")
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Train the 4 MTP-3 runs
    specs = [
        ("8m_compact_v4096_mtp3_s42", "roneneldan/TinyStories-8M", 4096, 20, 3e-4, 42, False, None),
        ("8m_compact_v4096_copyaug_mtp3_s42", "roneneldan/TinyStories-8M", 4096, 20, 3e-4, 42, True, None),
        (
            "8m_compact_v4096_copyaug_frozen_mtp3_s42",
            "roneneldan/TinyStories-8M",
            4096,
            15,
            1e-3,
            42,
            True,
            runs_dir / "8m_compact_v4096_copyaug_s42",
        ),
        ("1m_compact_v2048_mtp3_s42", "roneneldan/TinyStories-1M", 2048, 20, 5e-4, 42, False, None),
    ]

    trained_dirs: List[Path] = []
    for run_id, mname, vs, ep, lr, seed, aug_c, frozen_src in specs:
        d = train_mtp_run(
            run_id=run_id,
            model_name=mname,
            vocab_size=vs,
            epochs=ep,
            lr=lr,
            seed=seed,
            augment_copy=aug_c,
            freeze_backbone_from=frozen_src,
        )
        trained_dirs.append(d)

    # 2. Load eval datasets
    train_rows = load_jsonl(data_dir / "train.jsonl")
    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")
    clinc_rows = load_clinc_oos(500)
    curated_rows = build_curated_rows()

    seen_vals = {v.lower() for r in train_rows for v in r["args"].values()}
    unseen_ids = {r["id"] for r in test_clean if any(v.lower() not in seen_vals for v in r["args"].values())}
    seen_slot_ids = {r["id"] for r in test_clean if r["args"] and r["id"] not in unseen_ids}

    # 3. Benchmark all 4 runs at INT4 with 100% bit-exact assertions
    all_results: Dict[str, Dict] = {}
    print("\n" + "=" * 138)
    print(
        f"{'MTP-3 Model (Full INT4)':42s} | {'MB':>5s} | {'Clean':>6s} | {'MUn72':>6s} | {'CUn12':>6s} | "
        f"{'CLINC':>6s} | {'Tok/V':>5s} | {'PassX':>6s} | {'DecX':>5s} | {'PSRAMx':>6s} | {'Acc k1/k2/k3':>16s}"
    )
    print("-" * 138)

    for d in trained_dirs:
        res = benchmark_mtp_run(
            d, test_clean, test_asr, clinc_rows, curated_rows, unseen_ids, seen_slot_ids, device
        )
        all_results[res["run_id"]] = res

        for mode_label, key in [("Unconst", "clean_unconstrained"), ("+Trie  ", "clean_spantrie")]:
            acc = res[key]["accuracy"]
            eff = res[key]["efficiency"]
            cun = res["curated_spantrie_unseen_em"] if key == "clean_spantrie" else res["curated_unconstrained_unseen_em"]
            ak = "/".join(f"{x:.0f}" for x in eff["accept_rate_by_k_pct"])
            name = f"{res['run_id'][:33]} [{mode_label}]"
            print(
                f"{name:42s} | {res['mtp_total_int4_mb']:5.2f} | {acc['overall']['exact_match']:6.2f} | "
                f"{acc['m_unseen_em']:6.2f} | {cun:6.2f} | {res['clinc_oos_em']:6.2f} | "
                f"{eff['mean_tokens_per_verify']:5.2f} | {eff['total_pass_speedup']:5.2f}x | "
                f"{eff['decode_only_speedup']:4.2f}x | {eff['psram_traffic_speedup']:5.2f}x | {ak:>16s}"
            )
        ctrl = res["trie_forced_only_control"]
        print(
            f"   -> 0-param Trie-Forced-Only control    : avg_passes={ctrl['avg_passes']:.2f}/{ctrl['avg_tokens']:.2f} "
            f"| total_pass={ctrl['total_pass_speedup']:.2f}x | decode_only={ctrl['decode_only_speedup']:.2f}x"
        )

    print("=" * 138)
    out_path = res_dir / "mtp_study.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved MTP study results to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
