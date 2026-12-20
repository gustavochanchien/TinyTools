"""Comprehensive evaluation suite for TinyTools (Track 5.1.1):
  - Evaluates either a trained checkpoint (--run_dir) OR the unadapted base pretrained
    model (--eval_base_model) with zero-shot / 3-shot prompting.
  - Reports Exact Match, Tool Acc, Arg EM/F1, Syntax Validity, False-Trigger %,
    False-Abstention %, Avg Output Tokens/Command, and per-slice metrics
    (no_arg, single_arg, multi_arg, no_tool) on BOTH test_clean and test_asr_typo.
  - Supports simulated deployment weight quantization: --quant none | int8 | int4 (group-64).
  - Measures general-domain degradation via cross-vocabulary-comparable Bits-Per-Byte (BPB)
    on held-out TinyStories validation text.
  - For H-Net checkpoints, dumps learned dynamic chunk boundaries for paper visualizations.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from hnet_chunking import HNetAdaptedGPTNeo
from tool_schema import (
    END_TOK,
    NO_TOOL_LABEL,
    classify_error,
    format_prompt_ptr,
    parse_prediction,
    score_prediction,
)
from vocab_prune import PrunedByteBPETokenizer, compute_model_memory_stats


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def apply_simulated_weight_quantization(model: nn.Module, mode: str, group_size: int = 64) -> nn.Module:
    """Apply symmetric per-channel INT8 or group-wise INT4 (Q4_0-style) fake quantization
    to all 2D+ weight tensors (linear layers, convs, embeddings), skipping 1D norms/biases.
    """
    if mode == "none":
        return model

    q_model = copy.deepcopy(model)
    seen_ptrs = set()

    for name, param in q_model.named_parameters():
        if param.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(param.data_ptr())
        if param.ndim < 2:
            continue

        w = param.data.float()
        if mode == "int8":
            # Per-row (output channel) symmetric INT8 quantization
            flat = w.view(w.shape[0], -1)
            scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(flat / scale), -127, 127)
            param.data.copy_((q * scale).view_as(w).to(param.dtype))
        elif mode == "int4":
            # Group-wise symmetric INT4 quantization (group_size=64, matching llama.cpp Q4_0)
            orig_shape = w.shape
            flat = w.reshape(-1)
            pad_len = (group_size - (flat.numel() % group_size)) % group_size
            if pad_len > 0:
                flat_padded = F.pad(flat, (0, pad_len))
            else:
                flat_padded = flat
            groups = flat_padded.view(-1, group_size)
            scale = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
            q = torch.clamp(torch.round(groups / scale), -7, 7)
            deq = (q * scale).view(-1)[: flat.numel()].view(orig_shape)
            param.data.copy_(deq.to(param.dtype))
        else:
            raise ValueError(f"Unknown quantization mode: {mode}")

    return q_model


def load_trained_run(run_dir: Path, device: torch.device) -> Tuple[nn.Module, PrunedByteBPETokenizer, Dict]:
    cfg = json.loads((run_dir / "train_config.json").read_text(encoding="utf-8"))
    tok = PrunedByteBPETokenizer.load(run_dir / "tokenizer.json")
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name"])

    # Resize embedding / lm_head to match trained pruned vocab size
    d_model = base.transformer.wte.weight.shape[1]
    base.transformer.wte = nn.Embedding(tok.vocab_size, d_model)
    base.lm_head = nn.Linear(d_model, tok.vocab_size, bias=False)
    base.config.vocab_size = tok.vocab_size
    base.config.eos_token_id = tok.eos_token_id
    base.config.pad_token_id = tok.pad_token_id
    base.tie_weights()

    if cfg["arch"] == "hnet":
        model: nn.Module = HNetAdaptedGPTNeo(
            pretrained_gptneo=base,
            target_compression=cfg.get("target_compression", 3.0),
            ratio_loss_weight=cfg.get("ratio_loss_weight", 0.03),
            forced_boundary_ids=list(tok.special_token_ids),
        )
    else:
        model = base

    state = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, tok, cfg


@torch.no_grad()
def generate_batch_gptneo(
    model: AutoModelForCausalLM,
    prompts_ids: List[List[int]],
    max_new_tokens: int,
    eos_id: int,
    stop_ids: List[int],
    device: torch.device,
) -> List[List[int]]:
    """Fast left-padded batched greedy decoding for GPT-Neo models."""
    B = len(prompts_ids)
    max_p = max(len(p) for p in prompts_ids)
    input_ids = torch.full((B, max_p), eos_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_p), dtype=torch.long, device=device)

    for i, p in enumerate(prompts_ids):
        L = len(p)
        input_ids[i, max_p - L :] = torch.tensor(p, dtype=torch.long, device=device)
        attention_mask[i, max_p - L :] = 1

    stop_set = set(stop_ids) | {eos_id}
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    gen_tokens: List[List[int]] = [[] for _ in range(B)]

    past_key_values = None
    cur_input = input_ids
    cur_mask = attention_mask

    for _ in range(max_new_tokens):
        out = model(
            input_ids=cur_input,
            attention_mask=cur_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        next_tok_cpu = next_tok.tolist()

        for i in range(B):
            if not finished[i]:
                tid = next_tok_cpu[i]
                gen_tokens[i].append(tid)
                if tid in stop_set:
                    finished[i] = True

        if finished.all():
            break

        cur_input = next_tok.unsqueeze(-1)
        cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)

    return gen_tokens


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    tokenizer,
    rows: List[Dict],
    fmt: str,
    is_hnet: bool,
    device: torch.device,
    batch_size: int = 32,
    prefix_prompt: str = "",
    use_hf_tokenizer: bool = False,
) -> Tuple[Dict, List[Dict]]:
    """Run generation on a test split and compute overall + per-slice metrics + error buckets."""
    # Allow generous token budget for pure byte-level models (bytes are ~3.5-4x longer than BPE)
    if use_hf_tokenizer:
        max_new = 96
        eos_id = tokenizer.eos_token_id
        stop_ids = [eos_id]
        encode_fn = lambda s: tokenizer.encode(s)
        decode_fn = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    else:
        is_byte_mode = not tokenizer.bpe_ranks
        if fmt == "json":
            max_new = 220 if is_byte_mode else 80
        else:
            max_new = 128 if is_byte_mode else 48
        eos_id = tokenizer.eos_token_id
        stop_ids = [eos_id]
        if fmt in ("compact", "compact_ptr") and END_TOK in tokenizer.encoder:
            stop_ids.append(tokenizer.encoder[END_TOK])
        encode_fn = lambda s: tokenizer.encode(s, add_eos=False)
        decode_fn = lambda ids: tokenizer.decode(ids, skip_eos=True)

    def _row_prompt(row: Dict) -> str:
        return format_prompt_ptr(row["utt"]) if fmt == "compact_ptr" else row["prompt"]

    all_preds: List[Dict] = []
    slice_scores: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    error_counts: Counter = Counter()
    token_lengths: List[int] = []

    if is_hnet:
        # H-Net uses variable-length chunking; evaluate cleanly in small batches or single examples
        for row in tqdm(rows, desc="Evaluating (H-Net)", leave=False):
            p_ids = encode_fn(prefix_prompt + _row_prompt(row))
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            full_ids = model.generate_greedy(inp, max_new_tokens=max_new, eos_token_id=eos_id, stop_token_ids=stop_ids)
            gen_ids = full_ids[0, len(p_ids) :].tolist()
            # Trim trailing eos
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            pred_text = decode_fn(gen_ids)
            parsed = parse_prediction(pred_text, fmt, utt=row["utt"])
            scores = score_prediction(parsed, row["tool"], row["args"])
            err = classify_error(parsed, row["tool"], row["args"])

            token_lengths.append(len(gen_ids))
            error_counts[err] += 1
            slice_scores["overall"].append(scores)
            slice_scores[row["slice"]].append(scores)
            all_preds.append(
                {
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
                }
            )
    else:
        for start in tqdm(range(0, len(rows), batch_size), desc="Evaluating", leave=False):
            chunk = rows[start : start + batch_size]
            prompts_ids = [encode_fn(prefix_prompt + _row_prompt(r)) for r in chunk]
            batch_gen = generate_batch_gptneo(model, prompts_ids, max_new, eos_id, stop_ids, device)

            for row, gen_ids in zip(chunk, batch_gen):
                if eos_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(eos_id)]
                pred_text = decode_fn(gen_ids)
                parsed = parse_prediction(pred_text, fmt, utt=row["utt"])
                scores = score_prediction(parsed, row["tool"], row["args"])
                err = classify_error(parsed, row["tool"], row["args"])

                token_lengths.append(len(gen_ids))
                error_counts[err] += 1
                slice_scores["overall"].append(scores)
                slice_scores[row["slice"]].append(scores)
                all_preds.append(
                    {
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
                    }
                )

    def agg(items: List[Dict[str, float]]) -> Dict[str, float]:
        if not items:
            return {}
        keys = items[0].keys()
        out = {"n": len(items)}
        for k in keys:
            out[k] = round(100.0 * float(np.mean([x[k] for x in items])), 2)
        return out

    # Compute false-trigger rate specifically over NO_TOOL examples and false-abstention over tool examples
    no_tool_items = slice_scores.get("no_tool", [])
    tool_items = [x for s, lst in slice_scores.items() if s not in ("overall", "no_tool") for x in lst]

    summary = {
        "overall": agg(slice_scores["overall"]),
        "by_slice": {s: agg(lst) for s, lst in sorted(slice_scores.items()) if s != "overall"},
        "false_trigger_rate_on_no_tool": round(
            100.0 * float(np.mean([x["false_trigger"] for x in no_tool_items])), 2
        )
        if no_tool_items
        else 0.0,
        "false_abstention_rate_on_tools": round(
            100.0 * float(np.mean([x["false_abstention"] for x in tool_items])), 2
        )
        if tool_items
        else 0.0,
        "avg_output_tokens": round(float(np.mean(token_lengths)), 2) if token_lengths else 0.0,
        "error_taxonomy": dict(error_counts),
    }
    return summary, all_preds


@torch.no_grad()
def evaluate_tinystories_bpb(
    model: nn.Module,
    tokenizer,
    is_hnet: bool,
    device: torch.device,
    use_hf_tokenizer: bool = False,
    num_stories: int = 120,
    max_seq_tokens: int = 256,
    cache_path: Path = Path("data/tinystories_val120.jsonl"),
) -> Dict[str, float]:
    """Compute cross-vocabulary-comparable Bits-Per-Byte (BPB) on held-out TinyStories
    validation stories to quantify general-domain forgetting from specialization.
    Caches the streamed validation stories locally so repeated evals are instant.
    """
    if cache_path.exists():
        stories = [json.loads(line)["text"] for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        stream = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        stories = []
        for row in stream:
            txt = row["text"].strip()
            if txt:
                stories.append(txt)
            if len(stories) >= num_stories:
                break
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            for txt in stories:
                f.write(json.dumps({"text": txt}, ensure_ascii=True) + "\n")

    total_nll_nats = 0.0
    total_bytes = 0
    total_tokens = 0

    for text in stories:
        if not text:
            continue
        if use_hf_tokenizer:
            ids = tokenizer.encode(text)[:max_seq_tokens]
            decoded_prefix = tokenizer.decode(ids[1:])
        else:
            ids = tokenizer.encode(text, add_eos=False)[:max_seq_tokens]
            decoded_prefix = tokenizer.decode(ids[1:], skip_eos=True)

        if len(ids) < 4:
            continue
        n_bytes = len(decoded_prefix.encode("utf-8"))
        if n_bytes == 0:
            continue

        inp = torch.tensor([ids], dtype=torch.long, device=device)
        if is_hnet:
            out = model(input_ids=inp, labels=inp)
            ce = float(out["ce_loss"].item())
        else:
            out = model(input_ids=inp, labels=inp)
            ce = float(out.loss.item())

        n_pred_toks = len(ids) - 1
        total_nll_nats += ce * n_pred_toks
        total_tokens += n_pred_toks
        total_bytes += n_bytes

    bpb = total_nll_nats / (max(total_bytes, 1) * math.log(2.0))
    return {
        "tinystories_bpb": round(bpb, 4),
        "tinystories_token_ppl": round(math.exp(min(total_nll_nats / max(total_tokens, 1), 20.0)), 2),
        "evaluated_bytes": total_bytes,
    }


@torch.no_grad()
def dump_hnet_boundaries(
    model: HNetAdaptedGPTNeo,
    tokenizer: PrunedByteBPETokenizer,
    rows: List[Dict],
    device: torch.device,
    num_examples: int = 25,
) -> List[Dict]:
    """Extract learned dynamic chunk boundaries for paper visualization."""
    examples: List[Dict] = []
    for row in rows[:num_examples]:
        text = row["prompt"] + row["target_compact"]
        ids = tokenizer.encode(text, add_eos=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, return_routing=True)
        probs = out["boundary_probs"][0].cpu().tolist()
        bounds = out["boundaries"][0].cpu().tolist()
        tokens = [tokenizer.id_to_display_token(t) for t in ids]

        # Reconstruct segmented chunks as human-readable strings
        chunks: List[str] = []
        for tok, b in zip(tokens, bounds):
            if b > 0.5 or not chunks:
                chunks.append(tok)
            else:
                chunks[-1] += tok

        examples.append(
            {
                "id": row["id"],
                "utt": row["utt"],
                "tool": row["tool"],
                "compression_ratio": round(len(tokens) / max(len(chunks), 1), 3),
                "chunks": chunks,
                "tokens": tokens,
                "boundary_probs": [round(float(p), 3) for p in probs],
                "boundaries": [int(b > 0.5) for b in bounds],
            }
        )
    return examples


def build_few_shot_prefix(train_rows: List[Dict], fmt: str, k: int = 3) -> str:
    """Build a deterministic 3-shot prompt prefix for base pretrained model baseline."""
    target_key = "target_json" if fmt == "json" else "target_compact"
    chosen: List[Dict] = []
    for desired_slice in ["single_arg", "multi_arg", "no_tool"]:
        for r in train_rows:
            if r["slice"] == desired_slice:
                chosen.append(r)
                break
    return "\n".join(r["prompt"] + r[target_key] for r in chosen[:k]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TinyTools models.")
    parser.add_argument("--run_dir", type=Path, default=None, help="Path to trained SFT checkpoint dir.")
    parser.add_argument("--eval_base_model", type=str, default=None, help="Evaluate unadapted pretrained model ID.")
    parser.add_argument("--base_fmt", type=str, choices=["json", "compact"], default="json")
    parser.add_argument("--few_shot_k", type=int, default=0, help="Few-shot examples for base model baseline (0 or 3).")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument("--quant", type=str, choices=["none", "int8", "int4"], default="none")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--skip_bpb", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_clean = load_jsonl(args.data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(args.data_dir / "test_asr_typo.jsonl")

    prefix_prompt = ""
    if args.eval_base_model is not None:
        model = AutoModelForCausalLM.from_pretrained(args.eval_base_model).to(device)
        tokenizer = AutoTokenizer.from_pretrained(args.eval_base_model)
        fmt = args.base_fmt
        is_hnet = False
        use_hf_tok = True
        run_meta = {
            "mode": f"base_{args.few_shot_k}shot",
            "model_name": args.eval_base_model,
            "fmt": fmt,
            "arch": "gptneo",
            "vocab_size": int(model.config.vocab_size),
        }
        if args.few_shot_k > 0:
            train_rows = load_jsonl(args.data_dir / "train.jsonl")
            prefix_prompt = build_few_shot_prefix(train_rows, fmt, k=args.few_shot_k)
    elif args.run_dir is not None:
        model, tokenizer, cfg = load_trained_run(args.run_dir, device)
        fmt = cfg["fmt"]
        is_hnet = cfg["arch"] == "hnet"
        use_hf_tok = False
        run_meta = dict(cfg)
        run_meta["mode"] = "sft"
    else:
        raise ValueError("Provide either --run_dir or --eval_base_model")

    mem_stats = compute_model_memory_stats(model)
    if args.quant != "none":
        model = apply_simulated_weight_quantization(model, args.quant).to(device)
    model.eval()

    clean_summary, clean_preds = evaluate_split(
        model, tokenizer, test_clean, fmt, is_hnet, device, args.batch_size, prefix_prompt, use_hf_tok
    )
    asr_summary, asr_preds = evaluate_split(
        model, tokenizer, test_asr, fmt, is_hnet, device, args.batch_size, prefix_prompt, use_hf_tok
    )

    bpb_stats: Dict[str, float] = {}
    if not args.skip_bpb:
        try:
            bpb_stats = evaluate_tinystories_bpb(model, tokenizer, is_hnet, device, use_hf_tok)
        except Exception as exc:
            bpb_stats = {"error": str(exc)}

    result = {
        "meta": run_meta,
        "quant": args.quant,
        "memory": mem_stats,
        "test_clean": clean_summary,
        "test_asr_typo": asr_summary,
        "general_domain_forgetting": bpb_stats,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Save per-example predictions alongside summary for systematic error analysis
    preds_path = args.out_json.with_suffix(".preds.jsonl")
    with preds_path.open("w", encoding="utf-8") as f:
        for p in clean_preds:
            f.write(json.dumps(p, ensure_ascii=True) + "\n")

    if is_hnet and args.quant == "none":
        bounds = dump_hnet_boundaries(model, tokenizer, test_clean, device, num_examples=30)
        bounds_path = args.out_json.with_suffix(".boundaries.json")
        bounds_path.write_text(json.dumps(bounds, indent=2), encoding="utf-8")

    oc = clean_summary["overall"]
    oa = asr_summary["overall"]
    print(
        f"[{args.out_json.stem} | quant={args.quant}] "
        f"Clean EM={oc['exact_match']:.1f}% Tool={oc['tool_acc']:.1f}% Syn={oc['syntax_valid']:.1f}% "
        f"FT={clean_summary['false_trigger_rate_on_no_tool']:.1f}% Toks={clean_summary['avg_output_tokens']:.1f} | "
        f"ASR EM={oa['exact_match']:.1f}% | INT4={mem_stats['int4_mb']} MB | "
        f"BPB={bpb_stats.get('tinystories_bpb', 'n/a')}"
    )


if __name__ == "__main__":
    main()
