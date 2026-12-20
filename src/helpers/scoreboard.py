"""Unified Experiment Tracker & Scoreboard for TinyTools Exploratory Research.

Aggregates all baseline, Stage 2 BPB, MTP-3, external, Branch A/B/C, Real-ASR,
and real XIAO ESP32-S3 hardware results into:
  - `esp32-tool-lm/results/scoreboard.json` (machine-readable master database)
  - `esp32-tool-lm/results/experiment_journal.json` (chronological trial notes & verdicts)
  - `~/Projects/tinytools/EXPERIMENTS_LOG.md` (unified human-readable lab notebook)

Run `python src/helpers/scoreboard.py` anytime to refresh the unified document.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../tinytools/esp32-tool-lm
TOP_ROOT = REPO_ROOT.parent                      # .../tinytools
RES_DIR = REPO_ROOT / "results"
SCOREBOARD_JSON = RES_DIR / "scoreboard.json"
JOURNAL_JSON = RES_DIR / "experiment_journal.json"
EXPERIMENTS_LOG_MD = TOP_ROOT / "EXPERIMENTS_LOG.md"


def _fmt(v: Any, digits: int = 1, suffix: str = "") -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}{suffix}"
    return str(v)


def _est_ram_mb(params: float, d_model: int, n_layers: int, vocab_size: int, tmax: int = 128) -> float:
    """Equation (1) from tinytools.tex: INT4 Q4_0 weights + FP16 KV-cache + 16B/vocab entry."""
    w_bytes = params * (0.5 + 2.0 / 64.0)
    kv_bytes = 2 * n_layers * d_model * tmax * 2
    v_bytes = 16 * vocab_size
    return round((w_bytes + kv_bytes + v_bytes) / (1024 * 1024), 2)


def _infer_scale_dims(run_id: str) -> tuple[str, int, int]:
    rl = run_id.lower()
    if rl.startswith("1m") or "_1m" in rl:
        return "1M", 64, 8
    if rl.startswith("3m") or "_3m" in rl:
        return "3M", 128, 8
    if rl.startswith("8m") or "_8m" in rl or rl.startswith("r0") or rl.startswith("r1") or rl.startswith("r2") or rl.startswith("r3") or rl.startswith("r4") or rl.startswith("r5") or rl.startswith("r6") or rl.startswith("r7") or rl.startswith("r8"):
        return "8M", 256, 8
    return "Ext", 0, 0


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _base_entry(run_id: str, branch: str, scale: str, desc: str, status: str = "BASELINE") -> Dict[str, Any]:
    return {
        "id": run_id,
        "branch": branch,
        "scale": scale,
        "description": desc,
        "params_m": None,
        "int4_mb": None,
        "est_ram_mb": None,
        "clean_em_free": None,
        "clean_em_trie": None,
        "tool_acc": None,
        "multi_arg_em": None,
        "m_un72_trie": None,
        "c_un12_trie": None,
        "synth_noise_em": None,
        "real_asr_clean_em": None,
        "real_asr_noisy_em": None,
        "negation_12": None,
        "clinc_oos": None,
        "bpb_fp32": None,
        "bpb_int4": None,
        "mtp_pass_speedup": None,
        "mtp_decode_speedup": None,
        "bit_exact": None,
        "xiao_ms_per_cmd": None,
        "xiao_tok_s": None,
        "xiao_peak_psram_kb": None,
        "status": status,
        "notes": "",
    }


def collect_all_entries() -> Dict[str, Dict[str, Any]]:
    entries: Dict[str, Dict[str, Any]] = {}

    ood = _load_json(RES_DIR / "ood_and_challenge.json") or {}
    robust_ood = _load_json(RES_DIR / "robust_ood_and_challenge.json") or {}
    bpb_study = _load_json(RES_DIR / "bpb_preservation_study.json") or {}
    mtp_study = _load_json(RES_DIR / "mtp_study.json") or {}
    ext_models = _load_json(RES_DIR / "external_small_models.json") or {}
    real_asr = _load_json(RES_DIR / "real_asr_eval.json") or {}
    hw_xiao = _load_json(RES_DIR / "hardware_xiao_esp32s3.json") or {}

    # 1. Core Stage 1 / baseline INT4 runs (*_s42_qint4.json, *_robust_qint4.json)
    core_ids = [
        ("1m_json_v50k_s42", "Baseline", "1M JSON 50k vocab"),
        ("1m_compact_v50k_s42", "Baseline", "1M Compact 50k vocab"),
        ("1m_compact_v2048_s42", "Baseline", "1M Compact pruned 2k (Stage 1)"),
        ("1m_compact_byte256_s42", "Baseline", "1M Flat bytes (V=256)"),
        ("1m_compact_hnet256_s42", "Baseline", "1M H-Net dynamic bytes"),
        ("1m_compact_v2048_robust", "Baseline-Robust", "1M Compact 2k + CAD/Noise"),
        ("3m_json_v50k_s42", "Baseline", "3M JSON 50k vocab"),
        ("3m_compact_v50k_s42", "Baseline", "3M Compact 50k vocab"),
        ("3m_compact_v2048_s42", "Baseline", "3M Compact pruned 2k (Stage 1)"),
        ("3m_compact_byte256_s42", "Baseline", "3M Flat bytes (V=256)"),
        ("3m_compact_hnet256_s42", "Baseline", "3M H-Net dynamic bytes"),
        ("8m_json_v50k_s42", "Baseline", "8M JSON 50k vocab"),
        ("8m_compact_v50k_s42", "Baseline", "8M Compact 50k vocab"),
        ("8m_compact_v4096_s42", "Baseline", "8M Compact pruned 4k (no Stage 2)"),
        ("8m_compact_v2048_s42", "Baseline", "8M Compact pruned 2k (no Stage 2)"),
        ("8m_compact_byte256_s42", "Baseline", "8M Flat bytes (V=256)"),
        ("8m_compact_hnet256_s42", "Baseline", "8M H-Net dynamic bytes"),
        ("8m_compact_v4096_robust", "Baseline-Robust", "8M Compact 4k + CAD/Noise"),
        ("8m_compact_hnet256_robust", "Baseline-Robust", "8M H-Net + CAD/Noise"),
    ]
    for rid, branch, desc in core_ids:
        q4 = _load_json(RES_DIR / f"{rid}_qint4.json")
        q0 = _load_json(RES_DIR / f"{rid}_qnone.json")
        if not q4:
            continue
        scale, d_m, n_l = _infer_scale_dims(rid)
        e = _base_entry(rid, branch, scale, desc, status="BASELINE")
        mem = q4.get("memory", {})
        params = mem.get("total_params", 0)
        e["params_m"] = round(params / 1e6, 2) if params else None
        e["int4_mb"] = mem.get("int4_mb")
        vocab = q4.get("config", {}).get("vocab_size_actual", 4096 if "v4096" in rid else (2048 if "v2048" in rid else (50257 if "v50k" in rid else 300)))
        if params and d_m:
            e["est_ram_mb"] = _est_ram_mb(params, d_m, n_l, vocab)
        clean = q4.get("test_clean", {})
        asr = q4.get("test_asr_typo", {})
        e["clean_em_free"] = clean.get("overall", {}).get("exact_match")
        e["tool_acc"] = clean.get("overall", {}).get("tool_acc")
        e["multi_arg_em"] = clean.get("by_slice", {}).get("multi_arg", {}).get("exact_match")
        e["synth_noise_em"] = asr.get("overall", {}).get("exact_match")
        if q0 and isinstance(q0.get("tinystories_bpb"), dict):
            e["bpb_fp32"] = round(q0["tinystories_bpb"]["tinystories_bpb"], 2)
        elif q0 and isinstance(q0.get("tinystories_bpb"), (int, float)):
            e["bpb_fp32"] = round(q0["tinystories_bpb"], 2)

        o = ood.get(rid) or robust_ood.get(rid)
        if o:
            e["clinc_oos"] = o.get("clinc_oos", {}).get("overall", {}).get("exact_match")
            ec = o.get("edge_challenge", {}).get("by_slice", {})
            if "negation_cancel" in ec:
                e["negation_12"] = round(ec["negation_cancel"]["exact_match"], 1)
            if "unseen_entities" in ec:
                e["c_un12_trie"] = round(ec["unseen_entities"]["exact_match"], 1)
        entries[rid] = e

    # 2. Stage 2 BPB-preservation study runs
    bpb_descs = {
        "R0_baseline_massive4k": ("Stage2-BPB", "8M Naive MASSIVE 4k (no Stage 2)", "CONTROL"),
        "R0b_baseline_massive4k_copyaug": ("Stage2-BPB", "8M Naive 4k + CopyAug", "CONTROL"),
        "R1_balvocab": ("Stage2-BPB", "8M + Balanced 4k vocab", "BASELINE"),
        "R2_balvocab_heal": ("Stage2-BPB", "8M + Bal 4k + 24.5s Heal", "BASELINE"),
        "R3_bal_heal_replay": ("Stage2-BPB", "8M + Bal + Heal + 30% Replay", "CANDIDATE"),
        "R4_bal_heal_replay_kl": ("Stage2-BPB", "8M Stage 2 Hero (Bal+Heal+Rep+KL)", "PROMOTED"),
        "R5_bal_heal_replay_lora": ("Stage2-BPB", "8M Stage 2 + Merged LoRA r=16", "PRUNED"),
        "R6_bal_heal_replay_freeze_llrd": ("Stage2-BPB", "8M Stage 2 + Freeze h.0..2 + LLRD", "PRUNED"),
        "R7_hero_bal_heal_rep_kl_copyaug": ("Stage2-BPB", "8M Stage 2 + CopyAug (prompt+rep KL)", "PRUNED"),
        "R7b_hero_copyaug_repkl_replayonly": ("Stage2-BPB", "8M Stage 2 + CopyAug (replay-only KL)", "PROMOTED"),
        "R8_hero_lora_rep_kl_copyaug": ("Stage2-BPB", "8M Stage 2 + LoRA + CopyAug", "PRUNED"),
    }
    for rid, r in (bpb_study.get("runs") or {}).items():
        branch, desc, status = bpb_descs.get(rid, ("Stage2-BPB", rid, "CANDIDATE"))
        e = _base_entry(rid, branch, "8M", desc, status=status)
        mem = r.get("memory", {})
        params = mem.get("total_params", 7895808)
        e["params_m"] = round(params / 1e6, 2)
        e["int4_mb"] = mem.get("int4_mb", 4.0)
        e["est_ram_mb"] = _est_ram_mb(params, 256, 8, 4137)
        u = r.get("int4_unconstrained", {})
        t = r.get("int4_spantrie", {})
        e["clean_em_free"] = u.get("clean_em")
        e["clean_em_trie"] = t.get("clean_em")
        e["tool_acc"] = t.get("tool_acc")
        e["m_un72_trie"] = t.get("m_unseen_72")
        e["c_un12_trie"] = t.get("c_unseen_12")
        e["synth_noise_em"] = t.get("asr_em")
        e["negation_12"] = t.get("negation_12")
        e["clinc_oos"] = t.get("clinc_oos")
        e["bpb_fp32"] = round(r["bpb_fp32"]["tinystories_bpb"], 2) if "bpb_fp32" in r else None
        e["bpb_int4"] = round(r["bpb_int4"]["tinystories_bpb"], 2) if "bpb_int4" in r else None
        entries[rid] = e

    # 3. MTP-3 study runs
    for rid, r in mtp_study.items():
        scale, d_m, n_l = _infer_scale_dims(rid)
        e = _base_entry(rid, "MTP-3", scale, f"{rid} (DeepSeek-style MTP-3)", status="PROMOTED")
        e["int4_mb"] = r.get("mtp_total_int4_mb")
        cu = r.get("clean_unconstrained", {}).get("accuracy", {})
        ct = r.get("clean_spantrie", {}).get("accuracy", {})
        eff = r.get("clean_spantrie", {}).get("efficiency", {})
        e["clean_em_free"] = cu.get("overall", {}).get("exact_match")
        e["clean_em_trie"] = ct.get("overall", {}).get("exact_match")
        e["tool_acc"] = ct.get("overall", {}).get("tool_acc")
        e["multi_arg_em"] = ct.get("by_slice", {}).get("multi_arg", {}).get("exact_match")
        e["m_un72_trie"] = ct.get("m_unseen_em")
        e["c_un12_trie"] = r.get("curated_spantrie_unseen_em")
        e["synth_noise_em"] = r.get("asr_spantrie_em")
        e["clinc_oos"] = r.get("clinc_oos_em")
        e["mtp_pass_speedup"] = eff.get("total_pass_speedup")
        e["mtp_decode_speedup"] = eff.get("decode_only_speedup")
        e["bit_exact"] = eff.get("bit_exact_verified")
        entries[rid] = e

    # 4. External baselines
    if "bert_tiny" in ext_models:
        bt = ext_models["bert_tiny"]
        e = _base_entry("ext_bert_tiny", "External", "Ext", "BERT-Tiny (4.4M classifier, no slots)", status="CONTROL")
        e["params_m"] = round(bt["memory"]["total_params"] / 1e6, 2)
        e["int4_mb"] = bt["memory"]["int4_mb"]
        e["tool_acc"] = bt["int4_clean"]["tool_acc"]
        e["clinc_oos"] = bt["int4_clinc_oos"]["tool_acc"]
        entries["ext_bert_tiny"] = e
    if "smollm2_135m_sft" in ext_models:
        sm = ext_models["smollm2_135m_sft"]
        e = _base_entry("ext_smollm2_135m_fp32", "External", "Ext", "SmolLM2-135M JSON SFT (untuned FP32)", status="CONTROL")
        e["params_m"] = round(sm["memory"]["total_params"] / 1e6, 1)
        e["int4_mb"] = sm["memory"]["int4_mb"]
        e["clean_em_free"] = sm["fp_clean"]["overall"]["exact_match"]
        e["tool_acc"] = sm["fp_clean"]["overall"]["tool_acc"]
        e["multi_arg_em"] = sm["fp_clean"]["by_slice"]["multi_arg"]["exact_match"]
        e["synth_noise_em"] = sm["fp_asr"]["overall"]["exact_match"]
        e["notes"] = "Naive INT4 collapsed to 0%; diagnosed in Branch A4"
        entries["ext_smollm2_135m_fp32"] = e
    if "qwen25_05b_5shot" in ext_models:
        qw = ext_models["qwen25_05b_5shot"]
        e = _base_entry("ext_qwen25_05b_5shot", "External", "Ext", "Qwen2.5-0.5B-Instruct 5-shot (BF16)", status="CONTROL")
        e["params_m"] = round(qw["memory"]["total_params"] / 1e6, 1)
        e["int4_mb"] = qw["memory"]["int4_mb"]
        e["clean_em_free"] = qw["bf16_clean"]["overall"]["exact_match"]
        e["tool_acc"] = qw["bf16_clean"]["overall"]["tool_acc"]
        e["synth_noise_em"] = qw["bf16_asr"]["overall"]["exact_match"]
        e["clinc_oos"] = qw["bf16_clinc_oos"]["overall"]["exact_match"]
        e["negation_12"] = qw["bf16_edge_challenge"]["by_slice"]["negation_cancel"]["exact_match"]
        entries["ext_qwen25_05b_5shot"] = e

    # 5. Ingest any Branch A/B/C, Hero, MultiSeed, and Looped JSON result files
    result_globs = (
        list(RES_DIR.glob("branch_*.json"))
        + list(RES_DIR.glob("hero_*.json"))
        + list(RES_DIR.glob("release_*.json"))
        + list(RES_DIR.glob("looped_*.json"))
    )
    for p in sorted(result_globs):
        blob = _load_json(p)
        if not isinstance(blob, dict):
            continue
        runs_map = blob.get("runs", blob)
        if not isinstance(runs_map, dict):
            continue
        for rid, rec in runs_map.items():
            if not isinstance(rec, dict) or "branch" not in rec:
                continue
            base = _base_entry(rid, rec["branch"], rec.get("scale", "8M"), rec.get("description", rid), rec.get("status", "CANDIDATE"))
            base.update(rec)
            entries[rid] = base

    # 6. Merge Real-ASR scores if present
    for rid, asr_rec in (real_asr.get("models") or {}).items():
        if rid in entries:
            entries[rid]["real_asr_clean_em"] = asr_rec.get("real_asr_clean_em")
            entries[rid]["real_asr_noisy_em"] = asr_rec.get("real_asr_noisy_em")

    # 7. Merge Real XIAO ESP32-S3 hardware measurements if present
    for rid, hw_rec in (hw_xiao.get("models") or {}).items():
        if rid in entries:
            entries[rid]["xiao_ms_per_cmd"] = hw_rec.get("ms_per_cmd")
            entries[rid]["xiao_tok_s"] = hw_rec.get("decode_tok_s")
            entries[rid]["xiao_peak_psram_kb"] = hw_rec.get("peak_psram_kb")

    return entries


def load_journal() -> List[Dict[str, Any]]:
    data = _load_json(JOURNAL_JSON)
    if isinstance(data, list):
        return data
    # Seed initial journal with prior work already in repo
    seed = [
        {
            "date": "2026-11-30",
            "branch": "Baseline + Stage 2",
            "title": "CS388 Foundation: Compact DSL + Balanced 4k Pruning + Replay/KL + SpanTrie",
            "tried": "Trained TinyStories 1M/3M/8M across JSON 50k, Compact 50k/4k/2k, Flat Bytes, H-Net, Stage 2 BPB-preservation (R0-R8, R7b), CopyAug, and CAD/Noise.",
            "result": "TinyTools-8M (R4, 4.00 MB INT4 / 5.06 MB total RAM) hits 78.7% Clean EM (+SpanTrie), 0.70 INT4 BPB (vs 4.99 naive), 88.8% CLINC OOS. H-Net leads synthetic noise (50.8%) at -15 pt clean cost. LoRA r=16 & Layer Freezing drop 6-8 pts. CAD fixes negation (10/12) but tanks CLINC OOS (59.2%).",
            "verdict": "PROMOTED (R4/R7b Stage 2 + SpanTrie) | OPEN GAPS: Stage 2 at 1M/3M, joint CAD+KL, INT4 QAT, real ASR, real hardware.",
        },
        {
            "date": "2026-12-04",
            "branch": "MTP-3",
            "title": "DeepSeek-V3-Style Sequential Multi-Token Prediction (MTP-3) Self-Speculative Decoding",
            "tried": "Added 3 tiny sequential lookahead heads (+0.40 MB INT4 at 8M; +25 KB at 1M) sharing tied wte/lm_head with lossless greedy verification.",
            "result": "582/582 bit-exact with greedy + SpanTrie. 2.4-3.1x decode speedup, ~2.3x lower PSRAM traffic. Auxiliary loss boosted accuracy: 8M CopyAug+MTP-3+Trie -> 80.8% Clean EM (4.4 MB); 1M+MTP-3+Trie -> 79.7% Clean EM / 88.4% CLINC OOS in 0.36 MB INT4!",
            "verdict": "PROMOTED — must combine with Stage 2 BPB preservation & test on real XIAO ESP32-S3.",
        },
    ]
    JOURNAL_JSON.write_text(json.dumps(seed, indent=2), encoding="utf-8")
    return seed


def log_journal_entry(branch: str, title: str, tried: str, result: str, verdict: str) -> None:
    journal = load_journal()
    entry = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "branch": branch,
        "title": title,
        "tried": tried,
        "result": result,
        "verdict": verdict,
    }
    # Replace if same title exists, else append
    for i, item in enumerate(journal):
        if item.get("title") == title:
            journal[i] = entry
            break
    else:
        journal.append(entry)
    JOURNAL_JSON.write_text(json.dumps(journal, indent=2), encoding="utf-8")


def render_markdown(entries: Dict[str, Dict[str, Any]], journal: List[Dict[str, Any]]) -> str:
    hw_xiao = _load_json(RES_DIR / "hardware_xiao_esp32s3.json") or {}
    real_asr = _load_json(RES_DIR / "real_asr_eval.json") or {}

    lines: List[str] = [
        "# TinyTools Unified Experiments Log & Scoreboard",
        "",
        f"_Last auto-updated: {time.strftime('%Y-%m-%d %H:%M:%S')} — Source of truth: `esp32-tool-lm/results/scoreboard.json`_",
        "",
        "> **Research Workflow:** Explore candidate fine-tuning, decoding, memory, and architecture branches against one apples-to-apples scoreboard (including real **Seeed XIAO ESP32-S3 Sense** silicon numbers), then **collapse to the single best end-to-end path** for **Paper Draft v1 (ResearchGate)**.",
        "",
        "---",
        "",
        "## 1. Current Pareto Leaders (Exploratory Bake-Off)",
        "",
        "| Tier | Current Leader | Branch | INT4 MB | Clean +Trie | M-Un72 | Synth Noise | Real ASR | Neg/12 | CLINC OOS | INT4 BPB ↓ | MTP Speedup | XIAO ms/cmd |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for tier in ("1M", "3M", "8M"):
        cands = [e for e in entries.values() if e["scale"] == tier and (e["clean_em_trie"] or e["clean_em_free"])]
        if not cands:
            continue
        best = max(cands, key=lambda x: (x["clean_em_trie"] or x["clean_em_free"] or 0.0))
        em_show = best["clean_em_trie"] if best["clean_em_trie"] is not None else best["clean_em_free"]
        lines.append(
            f"| **{tier}** | `{best['id']}` | {best['branch']} | {_fmt(best['int4_mb'], 2)} | "
            f"**{_fmt(em_show, 1)}%** | {_fmt(best['m_un72_trie'], 1, '%')} | {_fmt(best['synth_noise_em'], 1, '%')} | "
            f"{_fmt(best['real_asr_clean_em'], 1, '%')} | {_fmt(best['negation_12'], 0, '%')} | "
            f"{_fmt(best['clinc_oos'], 1, '%')} | {_fmt(best['bpb_int4'], 2)} | "
            f"{_fmt(best['mtp_decode_speedup'], 2, '×')} | {_fmt(best['xiao_ms_per_cmd'], 0, ' ms')} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Real Hardware Benchmarks — Seeed XIAO ESP32-S3 Sense (8 MB OPI PSRAM / 8 MB Flash)",
        "",
    ])
    hw_models = hw_xiao.get("models") or {}
    if hw_models:
        lines.extend([
            "| Model / Config | Quant | Weights (KB) | Mode | Bit-Exact (Host) | Prefill (ms) | Decode (tok/s) | Avg Latency (ms/cmd) | MTP Speedup | Free PSRAM (KB) | Free SRAM (KB) |",
            "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for mid, h in hw_models.items():
            lines.append(
                f"| `{mid}` | {h.get('quant', 'Q4_0')} | {_fmt(h.get('weights_kb'), 1)} | {h.get('mode', 'std')} | "
                f"{h.get('bit_exact', '—')} | {_fmt(h.get('prefill_ms'), 1)} | {_fmt(h.get('decode_tok_s'), 2)} | "
                f"{_fmt(h.get('ms_per_cmd'), 1)} | {_fmt(h.get('wall_speedup'), 2, '×')} | "
                f"{_fmt(h.get('free_psram_kb'), 0)} | {_fmt(h.get('free_sram_kb'), 0)} |"
            )
    else:
        lines.append("_Pending Stage 0 XIAO ESP32-S3 flash & telemetry capture._")

    if real_asr:
        lines.extend([
            "",
            "---",
            "",
            f"## 3. Real Spoken-Audio ASR Benchmark (WER Clean: {_fmt(real_asr.get('wer_clean_pct'), 1)}% | Noisy: {_fmt(real_asr.get('wer_noisy_pct'), 1)}%)",
            "",
            f"Pipeline: `{real_asr.get('tts_engine', '—')}` → `ffmpeg` → `{real_asr.get('asr_engine', 'TranscribeServer')}` on all 582 `test_clean.jsonl` commands.",
            "",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 4. Complete Master Scoreboard (All Tried Runs — INT4 unless noted)",
        "",
        "| Run ID | Branch | Scale | Status | INT4 MB | Clean Free | Clean +Trie | Tool | Multi-Arg | M-Un72 | Synth Noise | Real ASR | Neg% | CLINC OOS | BPB (INT4) ↓ | MTP Dec× |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    branch_order = {
        "TinyTools-v2-Looped": -2,
        "Release-MultiSeed": -1,
        "Hero-Unified": 0,
        "BranchA-Scaling": 1,
        "BranchA-Joint": 2,
        "BranchA-QAT": 3,
        "BranchA-Sensitivity": 4,
        "Stage2-BPB": 5,
        "MTP-3": 6,
        "Baseline": 7,
        "Baseline-Robust": 8,
        "External": 9,
        "BranchB-Robot": 10,
        "BranchC-Frontier": 11,
    }
    ordered = sorted(
        entries.values(),
        key=lambda x: (branch_order.get(x["branch"], 99), x["scale"], x["id"]),
    )
    for e in ordered:
        bpb_val = e["bpb_int4"] if e["bpb_int4"] is not None else e["bpb_fp32"]
        bpb_str = _fmt(bpb_val, 2) + ("*" if (e["bpb_int4"] is None and e["bpb_fp32"] is not None) else "")
        lines.append(
            f"| `{e['id']}` | {e['branch']} | {e['scale']} | {e['status']} | {_fmt(e['int4_mb'], 2)} | "
            f"{_fmt(e['clean_em_free'], 1)} | {_fmt(e['clean_em_trie'], 1)} | {_fmt(e['tool_acc'], 1)} | "
            f"{_fmt(e['multi_arg_em'], 1)} | {_fmt(e['m_un72_trie'], 1)} | {_fmt(e['synth_noise_em'], 1)} | "
            f"{_fmt(e['real_asr_clean_em'], 1)} | {_fmt(e['negation_12'], 0)} | {_fmt(e['clinc_oos'], 1)} | "
            f"{bpb_str} | {_fmt(e['mtp_decode_speedup'], 2, '×')} |"
        )
    lines.append("")
    lines.append("_`*` in BPB column denotes FP32 BPB where INT4 BPB was not separately measured._")

    lines.extend([
        "",
        "---",
        "",
        "## 5. Chronological Experiment Journal (What We Tried, Results & Verdicts)",
        "",
    ])
    for item in journal:
        lines.append(f"### [{item['date']}] {item['branch']} — {item['title']}")
        lines.append(f"- **What we tried:** {item['tried']}")
        lines.append(f"- **Result:** {item['result']}")
        lines.append(f"- **Verdict:** {item['verdict']}")
        lines.append("")

    return "\n".join(lines) + "\n"


def rebuild_log() -> Dict[str, Dict[str, Any]]:
    entries = collect_all_entries()
    journal = load_journal()
    SCOREBOARD_JSON.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    md = render_markdown(entries, journal)
    EXPERIMENTS_LOG_MD.write_text(md, encoding="utf-8")
    print(f"[Scoreboard] Synced {len(entries)} runs & {len(journal)} journal entries -> {EXPERIMENTS_LOG_MD}")
    return entries


if __name__ == "__main__":
    rebuild_log()
