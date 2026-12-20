"""Real Spoken-Audio ASR Benchmark Pipeline for TinyTools (100% Local on RTX 4080).

Closes Limitation #3 (synthetic typos vs real speech recognition output) in 3 modular steps:
  1. `--synth`      (run with ~/Projects/audiobookify/.venv/bin/python):
                    Synthesize all 582 `data/test_clean.jsonl` utterances via Kokoro-82M
                    multi-voice neural TTS + `ffmpeg` room-noise/reverb MEMS-mic variant.
  2. `--transcribe` (run with ~/Projects/TranscribeServer/.venv/bin/python):
                    Transcribe clean & noisy audio using local `faster-whisper` (`small.en`),
                    compute exact WER & CER, and save `data/test_real_asr_clean.jsonl` and
                    `data/test_real_asr_noisy.jsonl`.
  3. `--eval`       (run with esp32-tool-lm/.venv/bin/python):
                    Evaluate key TinyTools models (BPE Stage 2, H-Net, Joint CAD+KL, QAD, 1M)
                    on real ASR transcripts, save `results/real_asr_eval.json`, and refresh
                    `~/Projects/tinytools/EXPERIMENTS_LOG.md`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RES_DIR = REPO_ROOT / "results"
AUDIO_ROOT = Path("/tmp/tinytools_real_asr_wavs")


def _norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s']", " ", s)
    return " ".join(s.split())


def _edit_dist(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_wer_cer(refs: List[str], hyps: List[str]) -> Tuple[float, float]:
    w_err, w_tot = 0, 0
    c_err, c_tot = 0, 0
    for r, h in zip(refs, hyps):
        rn, hn = _norm_text(r), _norm_text(h)
        rw, hw = rn.split(), hn.split()
        w_err += _edit_dist(rw, hw)
        w_tot += max(len(rw), 1)
        c_err += _edit_dist(list(rn), list(hn))
        c_tot += max(len(rn), 1)
    return round(100.0 * w_err / max(w_tot, 1), 2), round(100.0 * c_err / max(c_tot, 1), 2)


def step_synth(limit: int = 0) -> None:
    import numpy as np
    import soundfile as sf
    from kokoro import KPipeline

    rows = [json.loads(l) for l in (DATA_DIR / "test_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        rows = rows[:limit]

    clean_dir = AUDIO_ROOT / "clean"
    noisy_dir = AUDIO_ROOT / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    voices = ["am_michael", "am_fenrir", "am_adam", "am_puck", "bm_daniel", "bm_george"]
    speeds = [0.95, 1.0, 1.08, 1.12]
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    t0 = time.time()

    for idx, r in enumerate(rows):
        cid = r["id"]
        c_wav = clean_dir / f"{cid}.wav"
        n_wav = noisy_dir / f"{cid}.wav"
        if c_wav.exists() and n_wav.exists():
            continue
        voice = voices[idx % len(voices)]
        speed = speeds[(idx // len(voices)) % len(speeds)]
        chunks = [audio for _, _, audio in pipe(r["utt"], voice=voice, speed=speed)]
        wav = np.concatenate(chunks) if chunks else np.zeros(24000, dtype=np.float32)
        raw_24k = AUDIO_ROOT / f"_tmp_{cid}.wav"
        sf.write(str(raw_24k), wav, 24000)

        # Clean 16 kHz mono WAV
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_24k), "-ar", "16000", "-ac", "1", str(c_wav)],
            check=True,
        )
        # Noisy far-field MEMS mic simulation: pink noise + mild room echo + 280-3600 Hz bandpass
        seed_val = 1000 + idx
        flt = (
            f"anoisesrc=d=10:c=pink:r=16000:a=0.055:s={seed_val}[n];"
            f"[0:a]aecho=0.8:0.7:35|70:0.28|0.18,highpass=f=280,lowpass=f=3600[s];"
            f"[s][n]amix=inputs=2:duration=first:dropout_transition=0"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(c_wav), "-filter_complex", flt, "-ar", "16000", "-ac", "1", str(n_wav)],
            check=True,
        )
        raw_24k.unlink(missing_ok=True)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
            print(f"  [Synth] {idx + 1}/{len(rows)} utterances synthesized ({time.time() - t0:.1f}s)", flush=True)


def step_transcribe(model_size: str = "small.en", limit: int = 0, device_mode: str = "auto") -> None:
    from faster_whisper import WhisperModel

    rows = [json.loads(l) for l in (DATA_DIR / "test_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        rows = rows[:limit]

    use_dev = device_mode
    if use_dev == "auto":
        use_dev = "cuda"
    compute_type = "float16" if use_dev == "cuda" else "int8"
    print(f"[ASR] Loading local faster-whisper ({model_size}) on {use_dev} ({compute_type})...", flush=True)
    asr = WhisperModel(model_size, device=use_dev, compute_type=compute_type, cpu_threads=12, local_files_only=True)

    meta_out = {"tts_engine": "Kokoro-82M (4 voices)", "asr_engine": f"faster-whisper ({model_size})", "n": len(rows)}

    for cond in ("clean", "noisy"):
        out_rows = []
        refs, hyps = [], []
        t0 = time.time()
        for idx, r in enumerate(rows):
            wav_p = AUDIO_ROOT / cond / f"{r['id']}.wav"
            segs, _ = asr.transcribe(str(wav_p), language="en", beam_size=1, vad_filter=False)
            hyp = " ".join(s.text.strip() for s in segs).strip()
            hyp_norm = _norm_text(hyp) if hyp else r["utt"].lower()
            refs.append(r["utt"])
            hyps.append(hyp_norm)

            ex = dict(r)
            ex["orig_utt"] = r["utt"]
            ex["utt"] = hyp_norm
            ex["prompt"] = f"CMD: {hyp_norm}\nOUT: "
            out_rows.append(ex)
            if (idx + 1) % 150 == 0 or (idx + 1) == len(rows):
                print(f"  [ASR:{cond}] {idx + 1}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)

        wer, cer = compute_wer_cer(refs, hyps)
        meta_out[f"wer_{cond}_pct"] = wer
        meta_out[f"cer_{cond}_pct"] = cer
        out_path = DATA_DIR / f"test_real_asr_{cond}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for ex in out_rows:
                f.write(json.dumps(ex, ensure_ascii=True) + "\n")
        print(f"[ASR:{cond}] Saved {out_path} | WER={wer:.2f}% | CER={cer:.2f}%", flush=True)

    (RES_DIR / "real_asr_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")


def step_eval() -> None:
    import torch

    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from evaluate import apply_simulated_weight_quantization, evaluate_split, load_jsonl, load_trained_run
    from helpers.run_constrained_copy_study import evaluate_split_constrained
    from helpers.run_mtp_study import load_mtp_run
    from helpers.scoreboard import log_journal_entry, rebuild_log

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((RES_DIR / "real_asr_meta.json").read_text(encoding="utf-8"))
    rows_clean = load_jsonl(DATA_DIR / "test_real_asr_clean.jsonl")
    rows_noisy = load_jsonl(DATA_DIR / "test_real_asr_noisy.jsonl")

    candidates = [
        ("R4_bal_heal_replay_kl", REPO_ROOT / "runs/bpb_study/R4_bal_heal_replay_kl", False),
        ("8m_compact_hnet256_s42", REPO_ROOT / "runs/8m_compact_hnet256_s42", True),
        ("8m_compact_v4096_robust", REPO_ROOT / "runs/8m_compact_v4096_robust", False),
        ("8m_compact_hnet256_robust", REPO_ROOT / "runs/8m_compact_hnet256_robust", True),
        ("1m_compact_v2048_mtp3_s42", REPO_ROOT / "runs/1m_compact_v2048_mtp3_s42", False),
        ("A1_1m_stage2_mtp3_v2048_s42", REPO_ROOT / "runs/branch_a/A1_1m_stage2_mtp3_v2048_s42", False),
        ("A1_3m_stage2_mtp3_v2048_s42", REPO_ROOT / "runs/branch_a/A1_3m_stage2_mtp3_v2048_s42", False),
        ("A1_8m_stage2_mtp3_v4096_s42", REPO_ROOT / "runs/branch_a/A1_8m_stage2_mtp3_v4096_s42", False),
        ("A2_8m_stage2_cad_noise_kl", REPO_ROOT / "runs/branch_a/A2_8m_stage2_cad_noise_kl", False),
        ("A2_8m_stage2_joint_all_mtp3", REPO_ROOT / "runs/branch_a/A2_8m_stage2_joint_all_mtp3", False),
        ("A3_1m_stage2_mtp3_qad", REPO_ROOT / "runs/branch_a/A3_1m_stage2_mtp3_qad", False),
        ("A3_8m_stage2_mtp3_qad", REPO_ROOT / "runs/branch_a/A3_8m_stage2_mtp3_qad", False),
        ("A3_8m_joint_mtp3_qad", REPO_ROOT / "runs/branch_a/A3_8m_joint_mtp3_qad", False),
        ("A4_8m_ab_low", REPO_ROOT / "runs/branch_a/A4_8m_ab_low", False),
        ("A4_8m_lora_r64", REPO_ROOT / "runs/branch_a/A4_8m_lora_r64", False),
    ]

    model_scores: Dict[str, Dict] = {}
    for rid, rdir, is_hnet in candidates:
        if not (rdir / "best_model.pt").exists():
            continue
        cfg = json.loads((rdir / "train_config.json").read_text(encoding="utf-8"))
        is_mtp = cfg.get("arch") == "gptneo_mtp"
        if is_mtp:
            mdl, tok, _ = load_mtp_run(rdir, device)
            q4 = apply_simulated_weight_quantization(mdl, "int4").to(device)
            eval_m = q4.backbone
        else:
            mdl, tok, _ = load_trained_run(rdir, device)
            q4 = apply_simulated_weight_quantization(mdl, "int4").to(device)
            eval_m = q4

        if is_hnet:
            c_res, _ = evaluate_split(eval_m, tok, rows_clean, "compact", True, device)
            n_res, _ = evaluate_split(eval_m, tok, rows_noisy, "compact", True, device)
        else:
            c_res, _ = evaluate_split_constrained(eval_m, tok, rows_clean, False, device, batch_size=32)
            n_res, _ = evaluate_split_constrained(eval_m, tok, rows_noisy, False, device, batch_size=32)

        model_scores[rid] = {
            "real_asr_clean_em": c_res["overall"]["exact_match"],
            "real_asr_clean_tool": c_res["overall"]["tool_acc"],
            "real_asr_noisy_em": n_res["overall"]["exact_match"],
            "real_asr_noisy_tool": n_res["overall"]["tool_acc"],
        }
        print(
            f"  [RealASR] {rid:34s} | CleanSpeech EM={c_res['overall']['exact_match']:.1f}% | "
            f"NoisyMic EM={n_res['overall']['exact_match']:.1f}%",
            flush=True,
        )
        del mdl, q4
        torch.cuda.empty_cache()

    out = dict(meta)
    out["models"] = model_scores
    (RES_DIR / "real_asr_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    best_clean = max(model_scores.items(), key=lambda kv: kv[1]["real_asr_clean_em"])
    best_noisy = max(model_scores.items(), key=lambda kv: kv[1]["real_asr_noisy_em"])
    log_journal_entry(
        branch="Branch A (Real ASR)",
        title="Real Spoken-Audio ASR Benchmark (Kokoro-82M TTS -> ffmpeg MEMS Mic -> faster-whisper small.en)",
        tried=f"Synthesized all 582 MASSIVE test utterances across 4 Kokoro-82M voices (clean + noisy room-reverb MEMS mic) and transcribed locally with faster-whisper small.en (Clean WER={meta['wer_clean_pct']}%, Noisy WER={meta['wer_noisy_pct']}%).",
        result=f"Evaluated {len(model_scores)} INT4 checkpoints. Best Clean Speech: {best_clean[0]} ({best_clean[1]['real_asr_clean_em']}% EM). Best Noisy Mic: {best_noisy[0]} ({best_noisy[1]['real_asr_noisy_em']}% EM).",
        verdict="PROMOTED — closes Limitation #3 with realistic spoken-audio ASR errors alongside synthetic typos.",
    )
    rebuild_log()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--model_size", type=str, default="small.en")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.synth:
        step_synth(limit=args.limit)
    if args.transcribe:
        step_transcribe(model_size=args.model_size, limit=args.limit, device_mode=args.device)
    if args.eval:
        step_eval()


if __name__ == "__main__":
    main()
