"""Evaluates Prompt-Span Constrained Decoding (+SpanTrie) across baseline & CopyAug
TinyTools checkpoints (8M 4k, 1M 2k, 8M H-Net 256B), after training the remaining
CopyAug seeds (8M s43, 1M s42/s43) for full statistical rigor.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from constrained_decode import (
    CompactSpanConstraint,
    generate_batch_gptneo_constrained,
    generate_hnet_constrained,
)
from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import (
    apply_simulated_weight_quantization,
    evaluate_split,
    load_jsonl,
    load_trained_run,
)
from tool_schema import classify_error, parse_prediction, score_prediction


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1)))


def run_cmd(cmd: List[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


@torch.no_grad()
def evaluate_split_constrained(
    model: torch.nn.Module,
    tokenizer,
    rows: List[Dict],
    is_hnet: bool,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[Dict, List[Dict]]:
    max_new = 128 if is_hnet else 48
    eos_id = tokenizer.eos_token_id
    all_preds: List[Dict] = []
    slice_scores: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    error_counts: Counter = Counter()
    token_lengths: List[int] = []

    if is_hnet:
        for row in tqdm(rows, desc="Constrained (H-Net)", leave=False):
            gen_ids = generate_hnet_constrained(model, tokenizer, row, max_new, device)
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            pred_text = tokenizer.decode(gen_ids, skip_eos=True)
            parsed = parse_prediction(pred_text, "compact")
            scores = score_prediction(parsed, row["tool"], row["args"])
            err = classify_error(parsed, row["tool"], row["args"])
            token_lengths.append(len(gen_ids))
            error_counts[err] += 1
            slice_scores["overall"].append(scores)
            slice_scores[row["slice"]].append(scores)
            all_preds.append({
                "id": row["id"],
                "slice": row["slice"],
                "utt": row["utt"],
                "gold_tool": row["tool"],
                "gold_args": row["args"],
                "pred_raw": pred_text,
                "pred_tool": parsed.tool,
                "pred_args": parsed.args,
                "valid_syntax": parsed.valid_syntax,
                "exact_match": scores["exact_match"],
                "error_type": err,
                "gen_tokens": len(gen_ids),
            })
    else:
        for start in tqdm(range(0, len(rows), batch_size), desc="Constrained", leave=False):
            chunk = rows[start : start + batch_size]
            batch_gen = generate_batch_gptneo_constrained(model, tokenizer, chunk, max_new, device)
            for row, gen_ids in zip(chunk, batch_gen):
                if eos_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(eos_id)]
                pred_text = tokenizer.decode(gen_ids, skip_eos=True)
                parsed = parse_prediction(pred_text, "compact")
                scores = score_prediction(parsed, row["tool"], row["args"])
                err = classify_error(parsed, row["tool"], row["args"])
                token_lengths.append(len(gen_ids))
                error_counts[err] += 1
                slice_scores["overall"].append(scores)
                slice_scores[row["slice"]].append(scores)
                all_preds.append({
                    "id": row["id"],
                    "slice": row["slice"],
                    "utt": row["utt"],
                    "gold_tool": row["tool"],
                    "gold_args": row["args"],
                    "pred_raw": pred_text,
                    "pred_tool": parsed.tool,
                    "pred_args": parsed.args,
                    "valid_syntax": parsed.valid_syntax,
                    "exact_match": scores["exact_match"],
                    "error_type": err,
                    "gen_tokens": len(gen_ids),
                })

    def agg(items: List[Dict[str, float]]) -> Dict[str, float]:
        if not items:
            return {}
        out = {"n": len(items)}
        for k in items[0].keys():
            out[k] = round(100.0 * float(np.mean([x[k] for x in items])), 2)
        return out

    no_tool_items = slice_scores.get("no_tool", [])
    tool_items = [x for s, lst in slice_scores.items() if s not in ("overall", "no_tool") for x in lst]
    summary = {
        "overall": agg(slice_scores["overall"]),
        "by_slice": {s: agg(lst) for s, lst in sorted(slice_scores.items()) if s != "overall"},
        "false_trigger_rate_on_no_tool": round(100.0 * float(np.mean([x["false_trigger"] for x in no_tool_items])), 2)
        if no_tool_items else 0.0,
        "false_abstention_rate_on_tools": round(100.0 * float(np.mean([x["false_abstention"] for x in tool_items])), 2)
        if tool_items else 0.0,
        "avg_output_tokens": round(float(np.mean(token_lengths)), 2) if token_lengths else 0.0,
        "error_taxonomy": dict(error_counts),
    }
    return summary, all_preds


def unseen_seen_metrics(preds: List[Dict], unseen_ids: set, seen_slot_ids: set) -> Dict[str, float]:
    def acc(id_set: set) -> float:
        sub = [p for p in preds if p["id"] in id_set]
        return round(100.0 * sum(p["exact_match"] for p in sub) / max(len(sub), 1), 2)
    return {
        "seen_slot_em": acc(seen_slot_ids),
        "unseen_em": acc(unseen_ids),
    }


def main() -> None:
    t0 = time.time()
    py = sys.executable
    data_dir = Path("data")
    runs_dir = Path("runs")
    res_dir = Path("results")

    # 1. Train the 3 fast remaining CopyAug checkpoints (~80 seconds total on RTX 4080)
    extra_specs = [
        ("8m_compact_v4096_copyaug_s43", "roneneldan/TinyStories-8M", "compact", 4096, "gptneo", 20, 3e-4, 43),
        ("1m_compact_v2048_copyaug_s42", "roneneldan/TinyStories-1M", "compact", 2048, "gptneo", 20, 5e-4, 42),
        ("1m_compact_v2048_copyaug_s43", "roneneldan/TinyStories-1M", "compact", 2048, "gptneo", 20, 5e-4, 43),
    ]
    for run_id, model_name, fmt, vocab, arch, epochs, lr, seed in extra_specs:
        out_dir = runs_dir / run_id
        if not (out_dir / "best_model.pt").exists():
            run_cmd([
                py, "src/train_sft.py",
                "--model_name", model_name,
                "--out_dir", str(out_dir),
                "--fmt", fmt,
                "--vocab_size", str(vocab),
                "--arch", arch,
                "--epochs", str(epochs),
                "--lr", str(lr),
                "--seed", str(seed),
                "--augment_copy",
            ])
        for q in ("none", "int4"):
            out_json = res_dir / f"{run_id}_q{q}.json"
            if not out_json.exists():
                cmd = [py, "src/evaluate.py", "--run_dir", str(out_dir), "--out_json", str(out_json), "--quant", q]
                if q == "int4":
                    cmd.append("--skip_bpb")
                run_cmd(cmd)

    # 2. Load splits
    train_rows = load_jsonl(data_dir / "train.jsonl")
    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")
    clinc_rows = load_clinc_oos(500)
    curated_rows = build_curated_rows()

    seen_vals = {v.lower() for r in train_rows for v in r["args"].values()}
    unseen_ids = {r["id"] for r in test_clean if any(v.lower() not in seen_vals for v in r["args"].values())}
    seen_slot_ids = {r["id"] for r in test_clean if r["args"] and r["id"] not in unseen_ids}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 3. Verify FSM acceptance on test_clean with 8M 4k tokenizer
    _, sample_tok, _ = load_trained_run(runs_dir / "8m_compact_v4096_copyaug_s42", device)
    accepted = 0
    for r in test_clean:
        c = CompactSpanConstraint(r["utt"], sample_tok)
        ids = sample_tok.encode(r["target_compact"], add_eos=False)
        ok = True
        for tid in ids:
            if tid not in c.allowed_tokens():
                ok = False
                break
            c.step(tid)
        if ok:
            accepted += 1
    print(f"[OK] Prompt-Span FSM accepts {accepted}/{len(test_clean)} ({100*accepted/len(test_clean):.2f}%) gold test_clean targets verbatim.")

    # 4. Evaluate BOTH unconstrained and +SpanTrie constrained decoding at INT4
    eval_runs = [
        ("8m_compact_v4096_s42", False),
        ("8m_compact_v4096_s42", True),
        ("8m_compact_v4096_copyaug_s42", False),
        ("8m_compact_v4096_copyaug_s42", True),
        ("8m_compact_v4096_copyaug_s43", False),
        ("8m_compact_v4096_copyaug_s43", True),
        ("1m_compact_v2048_s42", False),
        ("1m_compact_v2048_s42", True),
        ("1m_compact_v2048_copyaug_s42", False),
        ("1m_compact_v2048_copyaug_s42", True),
        ("1m_compact_v2048_copyaug_s43", False),
        ("1m_compact_v2048_copyaug_s43", True),
        ("8m_compact_hnet256_s42", True),
    ]

    results: Dict[str, Dict] = {}
    clean_maps: Dict[str, Dict[str, float]] = {}
    chal_maps: Dict[str, Dict[str, float]] = {}
    loaded_cache = {}

    print("\n" + "=" * 134)
    print(
        f"{'Config (INT4)':38s} | {'Clean':>6s} | {'Tool':>5s} | {'Syn':>5s} | {'Seen':>6s} | "
        f"{'MUn72':>6s} | {'CUn12':>6s} | {'CUnTl':>6s} | {'ASRem':>6s} | {'ASRtl':>6s} | {'CLINC':>6s}"
    )
    print("-" * 134)

    for run_id, use_trie in eval_runs:
        key = f"{run_id}+trie" if use_trie else run_id
        if run_id not in loaded_cache:
            model, tok, cfg = load_trained_run(runs_dir / run_id, device)
            q_model = apply_simulated_weight_quantization(model, "int4").to(device)
            q_model.eval()
            loaded_cache[run_id] = (q_model, tok, cfg)
        q_model, tok, cfg = loaded_cache[run_id]
        is_hnet = cfg["arch"] == "hnet"

        if use_trie:
            cln_sum, cln_preds = evaluate_split_constrained(q_model, tok, test_clean, is_hnet, device, batch_size=32)
            asr_sum, _ = evaluate_split_constrained(q_model, tok, test_asr, is_hnet, device, batch_size=32)
            clinc_sum, _ = evaluate_split_constrained(q_model, tok, clinc_rows, is_hnet, device, batch_size=32)
            chal_sum, chal_preds = evaluate_split_constrained(q_model, tok, curated_rows, is_hnet, device, batch_size=32)
        else:
            cln_sum, cln_preds = evaluate_split(q_model, tok, test_clean, "compact", is_hnet, device, batch_size=32)
            asr_sum, _ = evaluate_split(q_model, tok, test_asr, "compact", is_hnet, device, batch_size=32)
            clinc_sum, _ = evaluate_split(q_model, tok, clinc_rows, "compact", is_hnet, device, batch_size=32)
            chal_sum, chal_preds = evaluate_split(q_model, tok, curated_rows, "compact", is_hnet, device, batch_size=32)

        ss = unseen_seen_metrics(cln_preds, unseen_ids, seen_slot_ids)
        clean_maps[key] = {p["id"]: float(p["exact_match"]) for p in cln_preds}
        chal_maps[key] = {p["id"]: float(p["exact_match"]) for p in chal_preds if p["slice"] == "unseen_entities"}

        oc = cln_sum["overall"]
        oa = asr_sum["overall"]
        cu = chal_sum["by_slice"]["unseen_entities"]
        clinc_rej = clinc_sum["overall"]["exact_match"]

        print(
            f"{key:38s} | {oc['exact_match']:5.1f}% | {oc['tool_acc']:4.1f}% | {oc['syntax_valid']:4.1f}% | "
            f"{ss['seen_slot_em']:5.1f}% | {ss['unseen_em']:5.1f}% | {cu['exact_match']:5.1f}% | "
            f"{cu['tool_acc']:5.1f}% | {oa['exact_match']:5.1f}% | {oa['tool_acc']:5.1f}% | {clinc_rej:5.1f}%"
        )

        results[key] = {
            "run_id": run_id,
            "use_trie": use_trie,
            "test_clean": cln_sum,
            "massive_seen_unseen": ss,
            "test_asr_typo": asr_sum,
            "clinc_oos_rej": clinc_rej,
            "edge_challenge": chal_sum,
            "unseen_challenge_preds": [p for p in chal_preds if p["slice"] == "unseen_entities"],
        }

    # 5. Exact McNemar significance tests
    pairs = [
        ("8m_compact_v4096_s42+trie", "8m_compact_v4096_s42", "8M 4k +Trie vs 8M 4k"),
        ("8m_compact_v4096_copyaug_s42+trie", "8m_compact_v4096_s42", "8M 4k +CopyAug+Trie vs 8M 4k"),
        ("8m_compact_v4096_copyaug_s42+trie", "8m_compact_v4096_copyaug_s42", "8M 4k +CopyAug+Trie vs +CopyAug"),
        ("1m_compact_v2048_s42+trie", "1m_compact_v2048_s42", "1M 2k +Trie vs 1M 2k"),
        ("1m_compact_v2048_copyaug_s42+trie", "1m_compact_v2048_s42", "1M 2k +CopyAug+Trie vs 1M 2k"),
    ]
    mcnemar = {}
    print("\n--- Exact Paired McNemar Tests (INT4) ---")
    for a, b, label in pairs:
        out_p = {}
        for sname, ids, pmap in [
            ("clean_all", set(clean_maps[a].keys()), clean_maps),
            ("massive_unseen_72", unseen_ids, clean_maps),
            ("challenge_unseen_12", set(chal_maps[a].keys()), chal_maps),
        ]:
            ao = sum(1 for k in ids if pmap[a][k] == 1.0 and pmap[b][k] == 0.0)
            bo = sum(1 for k in ids if pmap[a][k] == 0.0 and pmap[b][k] == 1.0)
            out_p[sname] = {"a_only": ao, "b_only": bo, "p": exact_mcnemar_p(ao, bo)}
        mcnemar[label] = out_p
        print(
            f"  {label:35s} | Clean p={out_p['clean_all']['p']:.2e} ({out_p['clean_all']['a_only']}/{out_p['clean_all']['b_only']}) "
            f"| MUn72 p={out_p['massive_unseen_72']['p']:.2e} ({out_p['massive_unseen_72']['a_only']}/{out_p['massive_unseen_72']['b_only']}) "
            f"| CUn12 p={out_p['challenge_unseen_12']['p']:.2e} ({out_p['challenge_unseen_12']['a_only']}/{out_p['challenge_unseen_12']['b_only']})"
        )

    out_path = res_dir / "constrained_copy_study.json"
    out_path.write_text(json.dumps({"runs": results, "mcnemar": mcnemar, "elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\nSaved Prompt-Span Constrained Copy study to {out_path} in {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
