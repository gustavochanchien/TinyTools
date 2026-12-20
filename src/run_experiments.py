"""Master experiment runner for TinyTools (RTX 4080).

Runs the complete Track 5.1.1 experimental matrix cleanly, skipping already-completed
runs so interrupted sessions resume effortlessly:
  1. Prepare Amazon MASSIVE (en-US) + ASR/typo test split
  2. Base pretrained baselines (0-shot and 3-shot) for TinyStories-1M, 3M, 8M
  3. Full tokenization-spectrum SFT sweep on TinyStories-8M (main study, 2 seeds):
       - Standard JSON SFT (V=50257)
       - Compact Tool-Token SFT (V=50257)
       - Byte-Safe Pruned BPE Compact SFT (V=4096, V=2048)
       - Pure 256-Byte Tokenizer-Free Compact SFT (V=256)
       - H-Net-Style Dynamic Chunking Compact SFT (V=256)
  4. Scaling curve across TinyStories-1M and TinyStories-3M (JSON full, Compact full,
     Pruned 2048, Byte 256, H-Net 256)
  5. Post-training quantization evaluation (INT8 & INT4) across all adapted checkpoints
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--byte_epochs", type=int, default=28, help="Extra epochs for pure-byte & H-Net models.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--quick_smoke", action="store_true", help="Run a tiny 1-epoch smoke test of the pipeline.")
    args = parser.parse_args()

    py = sys.executable
    data_dir = Path("data")
    runs_dir = Path("runs")
    res_dir = Path("results")
    runs_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    # 1. Prepare dataset
    if not (data_dir / "train.jsonl").exists():
        run_cmd([py, "src/prepare_data.py", "--out_dir", str(data_dir)])

    if args.quick_smoke:
        smoke_run = runs_dir / "smoke_1m_hnet"
        run_cmd([
            py, "src/train_sft.py",
            "--model_name", "roneneldan/TinyStories-1M",
            "--out_dir", str(smoke_run),
            "--fmt", "compact", "--vocab_size", "256", "--arch", "hnet",
            "--epochs", "1", "--batch_size", "32",
        ])
        run_cmd([
            py, "src/evaluate.py",
            "--run_dir", str(smoke_run),
            "--out_json", str(res_dir / "smoke_1m_hnet.json"),
            "--quant", "int4", "--skip_bpb",
        ])
        print("\nSmoke test passed!")
        return

    # 2. Base pretrained baselines (0-shot and 3-shot JSON)
    for tag, model_name in [
        ("1m", "roneneldan/TinyStories-1M"),
        ("3m", "roneneldan/TinyStories-3M"),
        ("8m", "roneneldan/TinyStories-8M"),
    ]:
        for k in [0, 3]:
            out_j = res_dir / f"base_{tag}_{k}shot_json.json"
            if not out_j.exists():
                run_cmd([
                    py, "src/evaluate.py",
                    "--eval_base_model", model_name,
                    "--base_fmt", "json",
                    "--few_shot_k", str(k),
                    "--out_json", str(out_j),
                ])

    # 3. Main experimental matrix
    experiments = [
        # --- TinyStories-8M (primary model: crosses below ESP32-S3 8MB ceiling when pruned!) ---
        ("8m_json_v50k_s42", "roneneldan/TinyStories-8M", "json", 50257, "gptneo", 42),
        ("8m_compact_v50k_s42", "roneneldan/TinyStories-8M", "compact", 50257, "gptneo", 42),
        ("8m_compact_v4096_s42", "roneneldan/TinyStories-8M", "compact", 4096, "gptneo", 42),
        ("8m_compact_v2048_s42", "roneneldan/TinyStories-8M", "compact", 2048, "gptneo", 42),
        ("8m_compact_byte256_s42", "roneneldan/TinyStories-8M", "compact", 256, "gptneo", 42),
        ("8m_compact_hnet256_s42", "roneneldan/TinyStories-8M", "compact", 256, "hnet", 42),
        # Second seed on primary 8M comparisons for statistical soundness
        ("8m_json_v50k_s43", "roneneldan/TinyStories-8M", "json", 50257, "gptneo", 43),
        ("8m_compact_v50k_s43", "roneneldan/TinyStories-8M", "compact", 50257, "gptneo", 43),
        ("8m_compact_v2048_s43", "roneneldan/TinyStories-8M", "compact", 2048, "gptneo", 43),
        ("8m_compact_byte256_s43", "roneneldan/TinyStories-8M", "compact", 256, "gptneo", 43),
        ("8m_compact_hnet256_s43", "roneneldan/TinyStories-8M", "compact", 256, "hnet", 43),
        # --- TinyStories-3M (true ~1-2 MB INT4 ESP32 scale) ---
        ("3m_json_v50k_s42", "roneneldan/TinyStories-3M", "json", 50257, "gptneo", 42),
        ("3m_compact_v50k_s42", "roneneldan/TinyStories-3M", "compact", 50257, "gptneo", 42),
        ("3m_compact_v2048_s42", "roneneldan/TinyStories-3M", "compact", 2048, "gptneo", 42),
        ("3m_compact_byte256_s42", "roneneldan/TinyStories-3M", "compact", 256, "gptneo", 42),
        ("3m_compact_hnet256_s42", "roneneldan/TinyStories-3M", "compact", 256, "hnet", 42),
        # --- TinyStories-1M (ultra-tiny <0.5 MB INT4 ESP32-S2 scale) ---
        ("1m_json_v50k_s42", "roneneldan/TinyStories-1M", "json", 50257, "gptneo", 42),
        ("1m_compact_v50k_s42", "roneneldan/TinyStories-1M", "compact", 50257, "gptneo", 42),
        ("1m_compact_v2048_s42", "roneneldan/TinyStories-1M", "compact", 2048, "gptneo", 42),
        ("1m_compact_byte256_s42", "roneneldan/TinyStories-1M", "compact", 256, "gptneo", 42),
        ("1m_compact_hnet256_s42", "roneneldan/TinyStories-1M", "compact", 256, "hnet", 42),
    ]

    for exp_id, model_name, fmt, vocab_size, arch, seed in experiments:
        rdir = runs_dir / exp_id
        if not (rdir / "best_model.pt").exists():
            # Slightly higher LR & epochs for tiny 1M / pure-byte / H-Net models
            lr = "5e-4" if ("1M" in model_name or vocab_size <= 256 or arch == "hnet") else "3e-4"
            ep = args.byte_epochs if (vocab_size <= 256 or arch == "hnet") else args.epochs
            run_cmd([
                py, "src/train_sft.py",
                "--model_name", model_name,
                "--data_dir", str(data_dir),
                "--out_dir", str(rdir),
                "--fmt", fmt,
                "--vocab_size", str(vocab_size),
                "--arch", arch,
                "--epochs", str(ep),
                "--batch_size", str(args.batch_size),
                "--lr", lr,
                "--seed", str(seed),
            ])

        # Evaluate FP32/FP16 + INT8 + INT4 (skip BPB on quantized runs to save time)
        for q in ["none", "int8", "int4"]:
            out_j = res_dir / f"{exp_id}_q{q}.json"
            if not out_j.exists():
                cmd = [
                    py, "src/evaluate.py",
                    "--run_dir", str(rdir),
                    "--data_dir", str(data_dir),
                    "--out_json", str(out_j),
                    "--quant", q,
                ]
                if q != "none":
                    cmd.append("--skip_bpb")
                run_cmd(cmd)

    print("\nAll experiments finished! Results saved in results/")


if __name__ == "__main__":
    main()
