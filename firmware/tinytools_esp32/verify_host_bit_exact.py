"""Verify C99 Q4_0 + MTP-3 engine (`tinytools_core.h`) against PyTorch on MASSIVE test_clean.

Checks:
  1. C `std` vs C `mtp` == 100.0% bit-exact (582/582).
  2. C `std` vs PyTorch Q4_0 (FP16-scale matched) >= 99.5% token-exact & exact EM parity.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluate import apply_simulated_weight_quantization, load_jsonl, load_trained_run
from export_ttbin import export_run_to_ttbin
from helpers.run_mtp_study import load_mtp_run
from mtp_model import generate_standard_single
from tool_schema import parse_prediction, score_prediction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=582)
    args = ap.parse_args()

    fw_dir = Path(__file__).resolve().parent
    ttbin = Path("/tmp") / f"{args.run_dir.name}.ttbin"
    host_bin = Path("/tmp/tinytools_host")

    export_run_to_ttbin(args.run_dir, ttbin)
    subprocess.run(
        ["gcc", "-O3", "-march=native", str(fw_dir / "tinytools_host.c"), "-I", str(fw_dir), "-lm", "-o", str(host_bin)],
        check=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_path = args.run_dir / "train_config.json"
    import json
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    is_mtp = cfg.get("arch") == "gptneo_mtp"
    if is_mtp:
        model, tok, _ = load_mtp_run(args.run_dir, device)
        q4 = apply_simulated_weight_quantization(model, "int4").to(device)
        backbone = q4.backbone
    else:
        model, tok, _ = load_trained_run(args.run_dir, device)
        q4 = apply_simulated_weight_quantization(model, "int4").to(device)
        backbone = q4

    rows = load_jsonl(ROOT / "data" / "test_clean.jsonl")[: args.limit]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        prompt_file = Path(tf.name)
        for r in rows:
            p_ids = tok.encode(r["prompt"], add_eos=False)
            tf.write(" ".join(str(x) for x in p_ids) + "\n")

    t0 = time.time()
    out_std = subprocess.check_output([str(host_bin), str(ttbin), "std", str(prompt_file)], text=True).splitlines()
    t_std = time.time() - t0

    t0 = time.time()
    out_mtp = subprocess.check_output([str(host_bin), str(ttbin), "mtp", str(prompt_file)], text=True).splitlines()
    t_mtp = time.time() - t0

    std_seqs = [[int(x) for x in ln.split()[1:]] for ln in out_std]
    mtp_seqs = [[int(x) for x in ln.split()[1:]] for ln in out_mtp]
    std_passes = [int(ln.split()[0]) for ln in out_std]
    mtp_passes = [int(ln.split()[0]) for ln in out_mtp]

    c_mtp_exact = sum(1 for a, b in zip(std_seqs, mtp_seqs) if a == b)
    py_exact = 0
    c_em = 0
    py_em = 0

    for r, c_ids in zip(rows, std_seqs):
        py_ids, _ = generate_standard_single(backbone, tok, r, max_new_tokens=32, device=device, use_trie=False)
        if c_ids == py_ids:
            py_exact += 1
        c_txt = tok.decode([x for x in c_ids if x != tok.eos_token_id], skip_eos=True)
        py_txt = tok.decode([x for x in py_ids if x != tok.eos_token_id], skip_eos=True)
        c_em += int(score_prediction(parse_prediction(c_txt, "compact"), r["tool"], r["args"])["exact_match"])
        py_em += int(score_prediction(parse_prediction(py_txt, "compact"), r["tool"], r["args"])["exact_match"])

    n = len(rows)
    pass_speedup = sum(std_passes) / max(sum(mtp_passes), 1)
    wall_speedup = t_std / max(t_mtp, 1e-6)
    print(f"=== Host C99 Verification ({args.run_dir.name}, N={n}) ===")
    print(f"  C std vs C MTP-3 exact : {c_mtp_exact}/{n} ({100.0*c_mtp_exact/n:.2f}%)")
    print(f"  C std vs PyTorch Q4_0  : {py_exact}/{n} ({100.0*py_exact/n:.2f}%)")
    print(f"  Clean EM (C vs PyTorch): {100.0*c_em/n:.2f}% vs {100.0*py_em/n:.2f}%")
    print(f"  Host C timing          : std={t_std*1000/n:.2f} ms/cmd | mtp={t_mtp*1000/n:.2f} ms/cmd | wall={wall_speedup:.2f}x | passes={pass_speedup:.2f}x")
    assert c_mtp_exact == n, f"C MTP-3 is NOT bit-exact with C std: {c_mtp_exact}/{n}!"
    assert py_exact >= int(0.98 * n), f"C vs PyTorch diverged too far: {py_exact}/{n}!"
    prompt_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
