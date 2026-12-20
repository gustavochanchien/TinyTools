"""Controlled Open-Vocabulary Slot-Copying Experiment Suite for TinyTools.

Compares:
  1. Generative Compact DSL (4k BPE) + Synthetic Nonce CopyAug
  2. Generative H-Net (256B) + Synthetic Nonce CopyAug
  3. Span-Pointer Compact DSL (4k BPE, zero extra data)
  4. Span-Pointer Compact DSL (4k BPE) + Synthetic Nonce CopyAug (2 seeds: 42, 43)
  5. Span-Pointer Compact DSL (1M, 2k BPE, 0.34 MB) — zero aug & + CopyAug

Evaluates every model (FP32 & INT4) on:
  - MASSIVE test_clean (Overall N=582, Seen-Slot n=194, Unseen-Slot n=72)
  - MASSIVE test_asr_typo (N=582, EM & Tool Acc)
  - External CLINC150 OOS (n=500, INT4)
  - Curated Edge Challenge (n=48, INT4; spotlighting Unseen Entities n=12)
  - Exact paired McNemar tests vs. generative TinyTools baselines.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import (
    apply_simulated_weight_quantization,
    evaluate_split,
    load_jsonl,
    load_trained_run,
)
from tool_schema import (
    format_prompt_ptr,
    format_target_compact_ptr,
    parse_prediction_compact_ptr,
)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return min(1.0, p)


def verify_pointer_roundtrip(data_dir: Path) -> None:
    """Assert 100.0% exact Span-Pointer round-trip coverage on MASSIVE splits & Edge Challenge."""
    for fname in ("train.jsonl", "val.jsonl", "test_clean.jsonl"):
        rows = load_jsonl(data_dir / fname)
        for r in rows:
            tgt = format_target_compact_ptr(r["utt"], r["tool"], r["args"])
            parsed = parse_prediction_compact_ptr(tgt, r["utt"])
            if not parsed.valid_syntax or parsed.tool != r["tool"] or parsed.args != r["args"]:
                raise AssertionError(
                    f"Pointer round-trip failed on {fname} {r['id']}: "
                    f"utt={r['utt']!r}, gold=({r['tool']}, {r['args']}), "
                    f"tgt={tgt!r}, parsed={parsed}"
                )
    for r in build_curated_rows():
        if r["slice"] == "heavy_asr":
            continue  # heavy_asr gold args are denoised spelling, not verbatim substrings
        tgt = format_target_compact_ptr(r["utt"], r["tool"], r["args"])
        parsed = parse_prediction_compact_ptr(tgt, r["utt"])
        if not parsed.valid_syntax or parsed.tool != r["tool"] or parsed.args != r["args"]:
            raise AssertionError(f"Pointer round-trip failed on challenge {r['id']}: {r['utt']!r} -> {parsed}")
    print("[OK] Verified 100.0% exact Span-Pointer DSL round-trip on train, val, test_clean, and clean challenge slices.")


def run_cmd(cmd: List[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def compute_unseen_seen_split(
    preds: List[Dict], unseen_ids: set, seen_slot_ids: set
) -> Dict[str, float]:
    def acc(id_set: set, key: str) -> float:
        sub = [p for p in preds if p["id"] in id_set]
        if not sub:
            return 0.0
        if key == "tool_acc":
            vals = [1.0 if (p["valid_syntax"] and p["pred_tool"] == p["gold_tool"]) else 0.0 for p in sub]
        else:
            vals = [float(p["exact_match"]) for p in sub]
        return round(100.0 * sum(vals) / len(vals), 2)

    return {
        "n_unseen": len(unseen_ids),
        "unseen_em": acc(unseen_ids, "exact_match"),
        "unseen_tool": acc(unseen_ids, "tool_acc"),
        "n_seen_slot": len(seen_slot_ids),
        "seen_slot_em": acc(seen_slot_ids, "exact_match"),
        "seen_slot_tool": acc(seen_slot_ids, "tool_acc"),
    }


def main() -> None:
    t0 = time.time()
    data_dir = Path("data")
    runs_dir = Path("runs")
    res_dir = Path("results")
    verify_pointer_roundtrip(data_dir)

    py = sys.executable

    # Training runs: (run_id, model_name, fmt, vocab_size, arch, epochs, lr, seed, aug_copy)
    specs = [
        ("8m_compact_v4096_copyaug_s42", "roneneldan/TinyStories-8M", "compact", 4096, "gptneo", 20, 3e-4, 42, True),
        ("8m_compact_hnet256_copyaug_s42", "roneneldan/TinyStories-8M", "compact", 256, "hnet", 28, 5e-4, 42, True),
        ("8m_ptr_v4096_s42", "roneneldan/TinyStories-8M", "compact_ptr", 4096, "gptneo", 20, 3e-4, 42, False),
        ("8m_ptr_v4096_copyaug_s42", "roneneldan/TinyStories-8M", "compact_ptr", 4096, "gptneo", 20, 3e-4, 42, True),
        ("8m_ptr_v4096_copyaug_s43", "roneneldan/TinyStories-8M", "compact_ptr", 4096, "gptneo", 20, 3e-4, 43, True),
        ("1m_ptr_v2048_s42", "roneneldan/TinyStories-1M", "compact_ptr", 2048, "gptneo", 20, 5e-4, 42, False),
        ("1m_ptr_v2048_copyaug_s42", "roneneldan/TinyStories-1M", "compact_ptr", 2048, "gptneo", 20, 5e-4, 42, True),
    ]

    for run_id, model_name, fmt, vocab, arch, epochs, lr, seed, aug_copy in specs:
        out_dir = runs_dir / run_id
        if not (out_dir / "best_model.pt").exists():
            cmd = [
                py, "src/train_sft.py",
                "--model_name", model_name,
                "--out_dir", str(out_dir),
                "--fmt", fmt,
                "--vocab_size", str(vocab),
                "--arch", arch,
                "--epochs", str(epochs),
                "--lr", str(lr),
                "--seed", str(seed),
            ]
            if aug_copy:
                cmd.append("--augment_copy")
            run_cmd(cmd)

        # Standard evaluate.py at FP32 and INT4 (skip BPB on int4 to save time; compute BPB on FP32)
        for q in ("none", "int4"):
            out_json = res_dir / f"{run_id}_q{q}.json"
            if not out_json.exists():
                cmd = [
                    py, "src/evaluate.py",
                    "--run_dir", str(out_dir),
                    "--out_json", str(out_json),
                    "--quant", q,
                ]
                if q == "int4":
                    cmd.append("--skip_bpb")
                run_cmd(cmd)

    # Identify MASSIVE test_clean unseen-slot (n=72) vs seen-slot (n=194) subsets strictly from train.jsonl
    train_rows = load_jsonl(data_dir / "train.jsonl")
    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    seen_vals = {v.lower() for r in train_rows for v in r["args"].values()}
    unseen_ids = {r["id"] for r in test_clean if any(v.lower() not in seen_vals for v in r["args"].values())}
    seen_slot_ids = {r["id"] for r in test_clean if r["args"] and r["id"] not in unseen_ids}

    # Evaluate OOD (CLINC150) & Curated Edge Challenge on all new runs (INT4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clinc_rows = load_clinc_oos(500)
    curated_rows = build_curated_rows()

    existing_ood = json.loads((res_dir / "ood_and_challenge.json").read_text(encoding="utf-8"))

    study_runs = [
        "8m_json_v50k_s42",
        "8m_compact_v50k_s42",
        "8m_compact_v4096_s42",
        "8m_compact_hnet256_s42",
        "1m_compact_v2048_s42",
        "8m_compact_v4096_copyaug_s42",
        "8m_compact_hnet256_copyaug_s42",
        "8m_ptr_v4096_s42",
        "8m_ptr_v4096_copyaug_s42",
        "8m_ptr_v4096_copyaug_s43",
        "1m_ptr_v2048_s42",
        "1m_ptr_v2048_copyaug_s42",
    ]

    summary_out: Dict[str, Dict] = {}
    clean_pred_maps: Dict[str, Dict[str, float]] = {}
    chal_pred_maps: Dict[str, Dict[str, float]] = {}

    print("\n" + "=" * 130)
    print(
        f"{'Run':30s} | {'INT4':>5s} | {'Toks':>4s} | {'Clean':>6s} | {'Seen':>6s} | "
        f"{'M-Unseen':>8s} | {'C-Unseen':>8s} | {'ASR-EM':>6s} | {'ASR-Tl':>6s} | {'CLINC':>6s} | {'BPB':>5s}"
    )
    print("-" * 130)

    for run_id in study_runs:
        qnone_path = res_dir / f"{run_id}_qnone.json"
        qint4_path = res_dir / f"{run_id}_qint4.json"
        preds_int4_path = res_dir / f"{run_id}_qint4.preds.jsonl"

        res_fp = json.loads(qnone_path.read_text(encoding="utf-8"))
        res_i4 = json.loads(qint4_path.read_text(encoding="utf-8"))
        preds_i4 = load_jsonl(preds_int4_path)
        split_stats = compute_unseen_seen_split(preds_i4, unseen_ids, seen_slot_ids)
        clean_pred_maps[run_id] = {p["id"]: float(p["exact_match"]) for p in preds_i4}

        if run_id in existing_ood:
            ood_entry = existing_ood[run_id]
        else:
            model, tok, cfg = load_trained_run(runs_dir / run_id, device)
            model = apply_simulated_weight_quantization(model, "int4").to(device)
            model.eval()
            is_hnet = cfg["arch"] == "hnet"
            fmt = cfg["fmt"]
            clinc_sum, _ = evaluate_split(model, tok, clinc_rows, fmt, is_hnet, device, batch_size=32)
            chal_sum, chal_preds = evaluate_split(model, tok, curated_rows, fmt, is_hnet, device, batch_size=32)
            ood_entry = {
                "quant": "int4",
                "clinc_oos": clinc_sum,
                "edge_challenge": chal_sum,
                "edge_challenge_preds": chal_preds,
            }

        chal_pred_maps[run_id] = {
            p["id"]: float(p["exact_match"])
            for p in ood_entry["edge_challenge_preds"]
            if p["slice"] == "unseen_entities"
        }

        mem = res_i4["memory"]
        oc_fp = res_fp["test_clean"]["overall"]
        oc_i4 = res_i4["test_clean"]["overall"]
        oa_i4 = res_i4["test_asr_typo"]["overall"]
        clinc_rej = ood_entry["clinc_oos"]["overall"]["exact_match"]
        chal_bs = ood_entry["edge_challenge"]["by_slice"]
        bpb = res_fp.get("general_domain_forgetting", {}).get("tinystories_bpb", None)
        toks = res_i4["test_clean"]["avg_output_tokens"]

        print(
            f"{run_id:30s} | {mem['int4_mb']:5.2f} | {toks:4.1f} | {oc_i4['exact_match']:5.1f}% | "
            f"{split_stats['seen_slot_em']:5.1f}% | {split_stats['unseen_em']:7.1f}% | "
            f"{chal_bs['unseen_entities']['exact_match']:7.1f}% | {oa_i4['exact_match']:5.1f}% | "
            f"{oa_i4['tool_acc']:5.1f}% | {clinc_rej:5.1f}% | {str(round(bpb, 2)) if bpb else 'n/a':>5s}"
        )

        summary_out[run_id] = {
            "memory": mem,
            "vocab_size": res_i4["meta"].get("vocab_size_actual", res_i4["meta"].get("vocab_size")),
            "fp32_clean_em": oc_fp["exact_match"],
            "int4_clean_overall": oc_i4,
            "int4_clean_by_slice": res_i4["test_clean"]["by_slice"],
            "int4_clean_taxonomy": res_i4["test_clean"]["error_taxonomy"],
            "int4_clean_toks": toks,
            "int4_massive_seen_unseen": split_stats,
            "int4_asr_overall": oa_i4,
            "clinc_oos_rej": clinc_rej,
            "edge_challenge_by_slice": chal_bs,
            "edge_challenge_unseen_preds": [
                p for p in ood_entry["edge_challenge_preds"] if p["slice"] == "unseen_entities"
            ],
            "tinystories_bpb": bpb,
        }

    # Compute exact paired McNemar tests against generative baselines
    mcnemar_pairs: List[Tuple[str, str, str]] = [
        ("8m_ptr_v4096_s42", "8m_compact_v4096_s42", "8M Ptr 4k (no aug) vs 8M Comp 4k"),
        ("8m_ptr_v4096_copyaug_s42", "8m_compact_v4096_s42", "8M Ptr 4k + CopyAug vs 8M Comp 4k"),
        ("8m_ptr_v4096_copyaug_s42", "8m_json_v50k_s42", "8M Ptr 4k + CopyAug vs 8M JSON 50k"),
        ("8m_compact_v4096_copyaug_s42", "8m_compact_v4096_s42", "8M Gen 4k + CopyAug vs 8M Comp 4k"),
        ("1m_ptr_v2048_copyaug_s42", "1m_compact_v2048_s42", "1M Ptr 2k + CopyAug vs 1M Comp 2k"),
    ]
    mcnemar_out: Dict[str, Dict] = {}
    print("\n--- Exact Paired McNemar Tests (INT4) ---")
    for a_id, b_id, label in mcnemar_pairs:
        res_pair = {}
        for subset_name, id_pool, pmap in [
            ("massive_clean_all", set(clean_pred_maps[a_id].keys()), clean_pred_maps),
            ("massive_unseen_72", unseen_ids, clean_pred_maps),
            ("challenge_unseen_12", set(chal_pred_maps[a_id].keys()), chal_pred_maps),
        ]:
            a_only = sum(1 for k in id_pool if pmap[a_id][k] == 1.0 and pmap[b_id][k] == 0.0)
            b_only = sum(1 for k in id_pool if pmap[a_id][k] == 0.0 and pmap[b_id][k] == 1.0)
            pval = exact_mcnemar_p(a_only, b_only)
            res_pair[subset_name] = {"a_only": a_only, "b_only": b_only, "p": pval}
        mcnemar_out[label] = res_pair
        print(
            f"  {label:40s} | CleanAll p={res_pair['massive_clean_all']['p']:.3e} ({res_pair['massive_clean_all']['a_only']}/{res_pair['massive_clean_all']['b_only']}) "
            f"| M-Unseen72 p={res_pair['massive_unseen_72']['p']:.3e} ({res_pair['massive_unseen_72']['a_only']}/{res_pair['massive_unseen_72']['b_only']}) "
            f"| C-Unseen12 p={res_pair['challenge_unseen_12']['p']:.3e} ({res_pair['challenge_unseen_12']['a_only']}/{res_pair['challenge_unseen_12']['b_only']})"
        )

    out_payload = {
        "runs": summary_out,
        "mcnemar": mcnemar_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = res_dir / "open_vocab_study.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete open-vocab study to {out_path} in {out_payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
