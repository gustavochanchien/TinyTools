"""Export any TinyTools PyTorch checkpoint (GPT-Neo or MTP-3) to aligned binary `.ttbin`
for the zero-dependency C99 / ESP32-S3 runtime (`tinytools_core.h`), and optionally
generate `bench_prompts.h` with real MASSIVE test prompts + PyTorch INT4 reference outputs.

Binary format (`TTB1` little-endian):
  Header (64 bytes, 16 x uint32):
    [0] magic = 0x31425454 ("TTB1")
    [1] version = 1
    [2] vocab_size (V)
    [3] d_model (D)
    [4] n_layers (L)
    [5] n_heads (H)
    [6] d_ff (4*D)
    [7] max_pos (truncated wpe rows, e.g. 256)
    [8] window_size (256)
    [9] num_mtp_heads (0 or 3)
    [10] mtp_hidden_mult (1)
    [11] eos_id
    [12] end_id
    [13] attn_type_mask (bit i = 1 if layer i is local, 0 if global)
    [14] reserved = 0
    [15] reserved = 0

  Payload (strictly ordered, 4-byte aligned where needed):
    - wte: Q4_0 [V, D]
    - wpe: Q4_0 [max_pos, D]
    - For layer l in 0..L-1:
        ln_1.weight (FP32 [D]), ln_1.bias (FP32 [D])
        q_proj (Q4_0 [D, D]), k_proj (Q4_0 [D, D]), v_proj (Q4_0 [D, D])
        out_proj (Q4_0 [D, D]), out_proj.bias (FP32 [D])
        ln_2.weight (FP32 [D]), ln_2.bias (FP32 [D])
        c_fc (Q4_0 [d_ff, D]), c_fc.bias (FP32 [d_ff])
        c_proj (Q4_0 [D, d_ff]), c_proj.bias (FP32 [D])
    - ln_f.weight (FP32 [D]), ln_f.bias (FP32 [D])
    - For mtp k in 0..num_mtp_heads-1:
        norm_h (FP32 [D]), norm_e (FP32 [D])
        proj (Q4_0 [D, 2*D])
        norm_mlp (FP32 [D])
        fc1 (Q4_0 [D*mult, D]), fc2 (Q4_0 [D, D*mult])
        out_norm (FP32 [D])

Each Q4_0 tensor is stored as blocks of 64 weights:
  uint16_t scale_fp16 (2 bytes) + uint8_t qs[32] (32 bytes, low nibble = even idx + 8, high nibble = odd idx + 8)
Total = 34 bytes per 64 weights (0.53125 bytes/weight, matching Eq. 1 of the paper).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluate import apply_simulated_weight_quantization, load_jsonl, load_trained_run
from helpers.run_mtp_study import load_mtp_run
from mtp_model import generate_standard_single
from tool_schema import END_TOK

GROUP_SIZE = 64
MAGIC_TTB1 = 0x31425454


def pack_q4_0(w_np: np.ndarray) -> bytes:
    """Pack a 2D float32 array into Q4_0 blocks (34 bytes per 64 weights)."""
    w = np.ascontiguousarray(w_np, dtype=np.float32)
    flat = w.reshape(-1)
    assert flat.size % GROUP_SIZE == 0, f"Shape {w.shape} (size {flat.size}) not divisible by 64"
    groups = flat.reshape(-1, GROUP_SIZE)
    scales_f32 = np.maximum(np.max(np.abs(groups), axis=1, keepdims=True), 1e-8) / 7.0
    # Store FP16 scales and quantize against the exact FP16-rounded scale so C == Python!
    scales_f16 = scales_f32.astype(np.float16)
    scales_eff = scales_f16.astype(np.float32)
    q = np.clip(np.round(groups / np.maximum(scales_eff, 1e-8)), -7, 7).astype(np.int8)
    u = (q + 8).astype(np.uint8)  # [1..15]
    lo = u[:, 0::2]
    hi = u[:, 1::2]
    packed = (lo | (hi << 4)).astype(np.uint8)  # (N_blocks, 32)
    scale_bytes = scales_f16.view(np.uint8).reshape(-1, 2)  # (N_blocks, 2)
    out = np.concatenate([scale_bytes, packed], axis=1)     # (N_blocks, 34)
    return out.tobytes()


def pack_f32(w_np: np.ndarray) -> bytes:
    return np.ascontiguousarray(w_np, dtype=np.float32).tobytes()


def export_run_to_ttbin(run_dir: Path, out_bin: Path, max_pos: int = 256) -> Dict:
    cfg = json.loads((run_dir / "train_config.json").read_text(encoding="utf-8"))
    is_mtp = cfg.get("arch") == "gptneo_mtp"
    device = torch.device("cpu")

    if is_mtp:
        model, tok, cfg = load_mtp_run(run_dir, device)
        backbone = model.backbone
        num_mtp = int(cfg["num_mtp_heads"])
        mtp_mult = 1
        p = "backbone.transformer."
    else:
        backbone, tok, cfg = load_trained_run(run_dir, device)
        model = backbone
        num_mtp = 0
        mtp_mult = 1
        p = "transformer."

    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    gcfg = backbone.config
    V = int(tok.vocab_size)
    D = int(gcfg.hidden_size)
    L = int(gcfg.num_layers)
    H = int(gcfg.num_heads)
    d_ff = int(sd[f"{p}h.0.mlp.c_fc.weight"].shape[0])
    window_size = int(getattr(gcfg, "window_size", 256))
    attn_types = list(getattr(gcfg, "attention_types", ["global" if i % 2 == 0 else "local" for i in range(L)]))
    # GPTNeo stores attention_types as [[["global", "local"], 4]] or flat list
    flat_types: List[str] = []
    if attn_types and isinstance(attn_types[0], list):
        for pat, rep in attn_types:
            flat_types.extend(pat * rep)
    else:
        flat_types = attn_types
    flat_types = flat_types[:L]
    attn_mask = 0
    for i, t in enumerate(flat_types):
        if t == "local":
            attn_mask |= (1 << i)

    eos_id = int(tok.eos_token_id)
    end_id = int(tok.encoder.get(END_TOK, eos_id))

    header = struct.pack(
        "<16I",
        MAGIC_TTB1,
        1,
        V,
        D,
        L,
        H,
        d_ff,
        max_pos,
        window_size,
        num_mtp,
        mtp_mult,
        eos_id,
        end_id,
        attn_mask,
        0,
        0,
    )

    chunks = [header]
    chunks.append(pack_q4_0(sd[f"{p}wte.weight"]))
    chunks.append(pack_q4_0(sd[f"{p}wpe.weight"][:max_pos]))

    for l in range(L):
        lp = f"{p}h.{l}."
        chunks.append(pack_f32(sd[f"{lp}ln_1.weight"]))
        chunks.append(pack_f32(sd[f"{lp}ln_1.bias"]))
        chunks.append(pack_q4_0(sd[f"{lp}attn.attention.q_proj.weight"]))
        chunks.append(pack_q4_0(sd[f"{lp}attn.attention.k_proj.weight"]))
        chunks.append(pack_q4_0(sd[f"{lp}attn.attention.v_proj.weight"]))
        chunks.append(pack_q4_0(sd[f"{lp}attn.attention.out_proj.weight"]))
        chunks.append(pack_f32(sd[f"{lp}attn.attention.out_proj.bias"]))
        chunks.append(pack_f32(sd[f"{lp}ln_2.weight"]))
        chunks.append(pack_f32(sd[f"{lp}ln_2.bias"]))
        chunks.append(pack_q4_0(sd[f"{lp}mlp.c_fc.weight"]))
        chunks.append(pack_f32(sd[f"{lp}mlp.c_fc.bias"]))
        chunks.append(pack_q4_0(sd[f"{lp}mlp.c_proj.weight"]))
        chunks.append(pack_f32(sd[f"{lp}mlp.c_proj.bias"]))

    chunks.append(pack_f32(sd[f"{p}ln_f.weight"]))
    chunks.append(pack_f32(sd[f"{p}ln_f.bias"]))

    for k in range(num_mtp):
        mp = f"mtp_heads.{k}."
        chunks.append(pack_f32(sd[f"{mp}norm_h.weight"]))
        chunks.append(pack_f32(sd[f"{mp}norm_e.weight"]))
        chunks.append(pack_q4_0(sd[f"{mp}proj.weight"]))
        chunks.append(pack_f32(sd[f"{mp}norm_mlp.weight"]))
        chunks.append(pack_q4_0(sd[f"{mp}fc1.weight"]))
        chunks.append(pack_q4_0(sd[f"{mp}fc2.weight"]))
        chunks.append(pack_f32(sd[f"{mp}out_norm.weight"]))

    blob = b"".join(chunks)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(blob)

    meta = {
        "run_id": run_dir.name,
        "ttbin_path": str(out_bin),
        "bytes": len(blob),
        "kb": round(len(blob) / 1024.0, 2),
        "mb": round(len(blob) / (1024.0 * 1024.0), 3),
        "vocab_size": V,
        "d_model": D,
        "n_layers": L,
        "n_heads": H,
        "d_ff": d_ff,
        "max_pos": max_pos,
        "num_mtp_heads": num_mtp,
        "eos_id": eos_id,
        "end_id": end_id,
    }
    print(f"[Export] {run_dir.name} -> {out_bin} ({meta['kb']} KB / {meta['mb']} MB, MTP={num_mtp})")
    return meta


def generate_bench_header(run_dir: Path, out_h: Path, n_prompts: int = 24) -> None:
    """Emit a C header with real tokenized MASSIVE prompts + PyTorch INT4 reference tokens."""
    cfg = json.loads((run_dir / "train_config.json").read_text(encoding="utf-8"))
    is_mtp = cfg.get("arch") == "gptneo_mtp"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if is_mtp:
        model, tok, _ = load_mtp_run(run_dir, device)
        q4 = apply_simulated_weight_quantization(model, "int4").to(device)
        backbone = q4.backbone
    else:
        model, tok, _ = load_trained_run(run_dir, device)
        q4 = apply_simulated_weight_quantization(model, "int4").to(device)
        backbone = q4

    rows = load_jsonl(ROOT / "data" / "test_clean.jsonl")
    # Stratified sample across all 4 slices
    by_sl: Dict[str, List[Dict]] = {}
    for r in rows:
        by_sl.setdefault(r["slice"], []).append(r)
    chosen: List[Dict] = []
    per_sl = max(1, n_prompts // 4)
    for sl in ("no_arg", "single_arg", "multi_arg", "no_tool"):
        chosen.extend(by_sl.get(sl, [])[:per_sl])
    chosen = chosen[:n_prompts]

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        f'#define TT_BENCH_MODEL_ID "{run_dir.name}"',
        f"#define TT_BENCH_N {len(chosen)}",
        "",
        "typedef struct {",
        "    const char *id;",
        "    const char *slice;",
        "    uint16_t prompt_len;",
        "    uint16_t ref_len;",
        "    const uint16_t *prompt_ids;",
        "    const uint16_t *ref_ids;",
        "} TTBenchCase;",
        "",
    ]

    for i, r in enumerate(chosen):
        p_ids = tok.encode(r["prompt"], add_eos=False)
        ref_ids, _ = generate_standard_single(backbone, tok, r, max_new_tokens=32, device=device, use_trie=False)
        p_str = ", ".join(str(x) for x in p_ids)
        r_str = ", ".join(str(x) for x in ref_ids)
        lines.append(f"static const uint16_t tt_p_{i}[] = {{{p_str}}};")
        lines.append(f"static const uint16_t tt_r_{i}[] = {{{r_str}}};")

    lines.append("")
    lines.append("static const TTBenchCase TT_BENCH_CASES[TT_BENCH_N] = {")
    for i, r in enumerate(chosen):
        p_ids = tok.encode(r["prompt"], add_eos=False)
        ref_ids, _ = generate_standard_single(backbone, tok, r, max_new_tokens=32, device=device, use_trie=False)
        lines.append(f'    {{"{r["id"]}", "{r["slice"]}", {len(p_ids)}, {len(ref_ids)}, tt_p_{i}, tt_r_{i}}},')
    lines.append("};")
    out_h.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[BenchHeader] Wrote {len(chosen)} stratified MASSIVE prompts -> {out_h}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--out_bin", type=Path, required=True)
    ap.add_argument("--bench_h", type=Path, default=None)
    ap.add_argument("--n_prompts", type=int, default=24)
    ap.add_argument("--max_pos", type=int, default=256)
    args = ap.parse_args()
    export_run_to_ttbin(args.run_dir, args.out_bin, max_pos=args.max_pos)
    if args.bench_h is not None:
        generate_bench_header(args.run_dir, args.bench_h, n_prompts=args.n_prompts)


if __name__ == "__main__":
    main()
