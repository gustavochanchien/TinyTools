"""Unified SFT training script for TinyTools (Track 5.1.1).

Supports all experimental regimes from a single codebase:
  - Standard JSON SFT (full 50k BPE)
  - Compact Tool-Token DSL SFT (full 50k BPE)
  - Byte-Safe Pruned BPE Compact SFT (V = 4096, 2048)
  - Pure 256-Byte Tokenizer-Free Compact SFT (V = 256)
  - H-Net-Style Dynamic Chunking Adaptation on raw 256 bytes + tool tokens

Logs exact parameter counts, FP16/INT8/INT4 memory footprints, train/val losses,
and saves the best validation checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

from hnet_chunking import HNetAdaptedGPTNeo
from prepare_data import perturb_asr_typo
from tool_schema import (
    NO_TOOL_LABEL,
    PTR_TOKENS,
    find_word_span,
    format_prompt,
    format_prompt_ptr,
    format_target_compact,
    format_target_compact_ptr,
    format_target_json,
)
from vocab_prune import (
    PrunedByteBPETokenizer,
    adapt_gptneo_vocab,
    build_pruned_tokenizer_and_mapping,
    compute_model_memory_stats,
    verify_tokenizer_roundtrip,
)


_NONCE_ONSETS = (
    "b", "br", "c", "cr", "d", "dr", "f", "fl", "g", "gr", "k", "kl",
    "kr", "l", "m", "n", "p", "pl", "pr", "q", "r", "s", "st", "t",
    "tr", "v", "vr", "w", "z", "zl",
)
_NONCE_VOWELS = ("a", "e", "i", "o", "u")
_NONCE_CODAS = ("", "", "n", "r", "s", "t", "l", "m", "k", "x", "nd", "rt", "ld")
_STOPWORDS_LEN4 = {
    "that", "this", "with", "from", "what", "when", "where", "have", "will",
    "your", "about", "would", "could", "should", "please", "there", "their",
    "which", "been", "were", "into", "some", "them", "they", "just", "know",
    "make", "like", "time", "need", "want", "tell", "give", "find", "show",
}


def _random_nonce_word(rng: random.Random) -> str:
    """Generate a domain-agnostic pronounceable synthetic pseudo-word (zero English overlap)."""
    n_syl = rng.choice([2, 2, 3, 3, 4])
    parts = []
    for s in range(n_syl):
        parts.append(rng.choice(_NONCE_ONSETS))
        parts.append(rng.choice(_NONCE_VOWELS))
        if s == n_syl - 1 or rng.random() < 0.35:
            parts.append(rng.choice(_NONCE_CODAS))
    return "".join(parts)


def _random_open_vocab_span(rng: random.Random) -> str:
    """Slot-agnostic synthetic OOV string (1-2 nonce words or numeric/alphanumeric token)."""
    u = rng.random()
    if u < 0.65:
        return _random_nonce_word(rng)
    if u < 0.85:
        return f"{_random_nonce_word(rng)} {_random_nonce_word(rng)}"
    if rng.random() < 0.55:
        hr = rng.randint(1, 12)
        mn = rng.randint(10, 59)
        ap = rng.choice(["am", "pm"])
        return f"{hr}:{mn:02d} {ap}"
    if rng.random() < 0.5:
        return f"{rng.choice('abcdefghjkmnpqrstuvwxyz')}{rng.randint(10, 99)}"
    return f"{rng.randint(11, 98)} percent"


def build_copy_augmentation_rows(train_rows: List[Dict], seed: int) -> List[Dict]:
    """Build balanced domain-agnostic open-vocab nonce copy augmentation rows (+~815 rows).

    Replaces verbatim slot spans in positive rows with random synthetic nonces/numerics,
    and injects synthetic nonces into a proportional 20% slice of NO_TOOL rows so models
    cannot exploit 'unknown subword fragments' as a shortcut for triggering tools.
    """
    rng = random.Random(seed + 1337)
    pos_with_slots = [r for r in train_rows if r["tool"] != NO_TOOL_LABEL and r["args"]]
    no_tool_rows = [r for r in train_rows if r["tool"] == NO_TOOL_LABEL]

    aug_rows: List[Dict] = []

    # 1. Positive slot-substitution copies (~650 rows)
    n_pos = min(650, len(pos_with_slots))
    pos_sample = rng.choices(pos_with_slots, k=n_pos)
    for idx, r in enumerate(pos_sample):
        words = r["utt"].strip().split()
        words_lo = [w.lower() for w in words]
        used_spans: List[Tuple[int, int]] = []
        replacements: List[Tuple[int, int, str, str]] = []  # (start, end, key, new_val)
        new_args_parts: Dict[str, List[str]] = {}
        ok = True

        for k in sorted(r["args"].keys()):
            sub_vals = [sv.strip() for sv in r["args"][k].split(" ; ") if sv.strip()]
            for sv in sub_vals:
                span = find_word_span(words_lo, sv, used_spans)
                if span is None:
                    ok = False
                    break
                used_spans.append(span)
                # Substitute each slot with 85% prob (keep 15% original in multi-slot cmds)
                if len(r["args"]) > 1 and rng.random() < 0.15:
                    new_val = sv
                else:
                    new_val = _random_open_vocab_span(rng)
                replacements.append((span[0], span[1], k, new_val))
                new_args_parts.setdefault(k, []).append(new_val)
            if not ok:
                break

        if not ok or not replacements:
            continue

        # Apply replacements right-to-left so word indices stay valid
        new_words = list(words)
        for s_idx, e_idx, _k, new_val in sorted(replacements, key=lambda x: x[0], reverse=True):
            new_words[s_idx : e_idx + 1] = new_val.split()

        new_utt = " ".join(new_words)
        new_args = {k: " ; ".join(vals) for k, vals in sorted(new_args_parts.items())}
        aug_rows.append({
            "id": f"aug_copy_pos_{idx}",
            "split": "train",
            "utt": new_utt,
            "tool": r["tool"],
            "args": new_args,
            "orig_intent": r.get("orig_intent", r["tool"]),
            "slice": r["slice"],
            "prompt": format_prompt(new_utt),
            "target_json": format_target_json(r["tool"], new_args),
            "target_compact": format_target_compact(r["tool"], new_args),
        })

    # 2. Balanced NO_TOOL copies with synthetic OOV words (~20% of added rows)
    n_neg = int(round(len(aug_rows) * 0.25))
    neg_sample = rng.choices(no_tool_rows, k=n_neg)
    for idx, r in enumerate(neg_sample):
        words = r["utt"].strip().split()
        cand_idxs = [
            i for i, w in enumerate(words)
            if len(w) >= 4 and w.isalpha() and w.lower() not in _STOPWORDS_LEN4
        ]
        if cand_idxs and rng.random() < 0.75:
            pos_i = rng.choice(cand_idxs)
            new_words = list(words)
            new_words[pos_i : pos_i + 1] = _random_open_vocab_span(rng).split()
            new_utt = " ".join(new_words)
        else:
            new_utt = r["utt"]
        aug_rows.append({
            "id": f"aug_copy_neg_{idx}",
            "split": "train",
            "utt": new_utt,
            "tool": NO_TOOL_LABEL,
            "args": {},
            "orig_intent": r.get("orig_intent", "no_tool_nonce"),
            "slice": "no_tool",
            "prompt": format_prompt(new_utt),
            "target_json": format_target_json(NO_TOOL_LABEL, {}),
            "target_compact": format_target_compact(NO_TOOL_LABEL, {}),
        })

    return aug_rows


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def row_prompt_and_target(row: Dict, fmt: str) -> Tuple[str, str]:
    if fmt == "json":
        return row["prompt"], row["target_json"]
    if fmt == "compact":
        return row["prompt"], row["target_compact"]
    if fmt == "compact_ptr":
        return format_prompt_ptr(row["utt"]), format_target_compact_ptr(row["utt"], row["tool"], row["args"])
    raise ValueError(f"Unknown format: {fmt}")


class ToolSFTDataset(Dataset):
    """Encodes (prompt, target) pairs with prompt tokens masked to -100 in labels."""

    def __init__(
        self,
        rows: List[Dict],
        tokenizer: PrunedByteBPETokenizer,
        fmt: str,
        max_len: int = 384,
    ) -> None:
        self.samples: List[Tuple[List[int], List[int]]] = []

        for row in rows:
            prompt_str, target_str = row_prompt_and_target(row, fmt)
            prompt_ids = tokenizer.encode(prompt_str, add_eos=False)
            target_ids = tokenizer.encode(target_str, add_eos=True)
            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids

            if len(input_ids) > max_len:
                # Truncate from the prompt side if ever needed so the target stays intact
                overflow = len(input_ids) - max_len
                input_ids = input_ids[overflow:]
                labels = labels[overflow:]

            self.samples.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    def collate(batch: List[Tuple[List[int], List[int]]]) -> Dict[str, torch.Tensor]:
        max_t = max(len(x[0]) for x in batch)
        B = len(batch)
        input_ids = torch.full((B, max_t), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_t), dtype=torch.long)
        labels = torch.full((B, max_t), -100, dtype=torch.long)

        for i, (ids, lbls) in enumerate(batch):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lbls, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device, is_hnet: bool) -> Dict[str, float]:
    model.eval()
    total_ce = 0.0
    total_tokens = 0
    comp_vals: List[float] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        n_valid = int((labels[:, 1:] != -100).sum().item())
        if n_valid == 0:
            continue

        if is_hnet:
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            ce = float(out["ce_loss"].item())
            comp_vals.append(float(out["actual_compression"].item()))
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            ce = float(out.loss.item())

        total_ce += ce * n_valid
        total_tokens += n_valid

    avg_ce = total_ce / max(total_tokens, 1)
    res = {"val_ce": avg_ce}
    if comp_vals:
        res["val_compression"] = float(np.mean(comp_vals))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyTools SFT models.")
    parser.add_argument("--model_name", type=str, default="roneneldan/TinyStories-8M")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--fmt", type=str, choices=["json", "compact", "compact_ptr"], default="compact")
    parser.add_argument("--vocab_size", type=int, default=50257, help="Base vocab size: 50257, 4096, 2048, or 256")
    parser.add_argument("--arch", type=str, choices=["gptneo", "hnet"], default="gptneo")
    parser.add_argument("--target_compression", type=float, default=3.0)
    parser.add_argument("--ratio_loss_weight", type=float, default=0.03)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--max_len", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--augment_robust",
        action="store_true",
        help="Add training-only Counterfactual Negation (CAD) + 35%% ASR-typo augmentation.",
    )
    parser.add_argument(
        "--augment_copy",
        action="store_true",
        help="Add balanced domain-agnostic synthetic nonce open-vocab copy augmentation.",
    )
    args = parser.parse_args()

    if args.arch == "hnet" and args.vocab_size != 256:
        print(f"Note: H-Net operates on raw bytes; overriding vocab_size {args.vocab_size} -> 256.")
        args.vocab_size = 256

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_train_rows = load_jsonl(args.data_dir / "train.jsonl")
    train_rows = list(base_train_rows)
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    meta = json.loads((args.data_dir / "schema_meta.json").read_text(encoding="utf-8"))

    if args.augment_robust:
        rng_aug = random.Random(args.seed + 777)
        neg_prefixes = [
            "do not ",
            "don't ",
            "dont ",
            "please do not ",
            "please don't ",
            "stop, do not ",
            "hold off, don't ",
            "never ",
            "no need to ",
            "actually don't ",
        ]
        pos_train = [r for r in base_train_rows if r["tool"] != NO_TOOL_LABEL]
        aug_rows: List[Dict] = []

        # 1. Counterfactual Negation Augmentation (~400 negated pairs -> NO_TOOL)
        neg_sample = rng_aug.sample(pos_train, min(400, len(pos_train)))
        for idx, r in enumerate(neg_sample):
            pref = rng_aug.choice(neg_prefixes)
            utt_neg = pref + r["utt"].strip().lower()
            aug_rows.append({
                "id": f"aug_neg_{idx}",
                "split": "train",
                "utt": utt_neg,
                "tool": NO_TOOL_LABEL,
                "args": {},
                "orig_intent": "counterfactual_negation",
                "slice": "no_tool",
                "prompt": format_prompt(utt_neg),
                "target_json": format_target_json(NO_TOOL_LABEL, {}),
                "target_compact": format_target_compact(NO_TOOL_LABEL, {}),
            })

        # 2. ASR-Typo Training Augmentation (35% of training examples with synthetic voice noise)
        asr_sample = rng_aug.sample(base_train_rows, int(round(0.35 * len(base_train_rows))))
        for idx, r in enumerate(asr_sample):
            noisy_utt = perturb_asr_typo(r["utt"], rng_aug)
            ex_n = dict(r)
            ex_n["id"] = f"aug_asr_{idx}"
            ex_n["utt"] = noisy_utt
            ex_n["prompt"] = format_prompt(noisy_utt)
            aug_rows.append(ex_n)

        train_rows = train_rows + aug_rows
        rng_aug.shuffle(train_rows)
        print(f"Robust augmentation enabled: +{len(aug_rows)} examples (total train={len(train_rows)})")

    if args.augment_copy:
        copy_aug = build_copy_augmentation_rows(base_train_rows, seed=args.seed)
        train_rows = train_rows + copy_aug
        random.Random(args.seed + 2026).shuffle(train_rows)
        print(f"Open-vocab copy augmentation enabled: +{len(copy_aug)} examples (total train={len(train_rows)})")

    if args.fmt == "compact":
        special_tokens = list(meta["special_tokens"])
    elif args.fmt == "compact_ptr":
        special_tokens = list(meta["special_tokens"]) + list(PTR_TOKENS)
    else:
        special_tokens = []

    # Build leak-free byte-safe tokenizer strictly from unaugmented base_train_rows
    # (so synthetic nonce strings stay genuinely OOV subword/byte fragments during training!)
    tok_source_rows = base_train_rows if args.augment_copy else train_rows
    train_texts = [p + t for p, t in (row_prompt_and_target(r, args.fmt) for r in tok_source_rows)]
    tokenizer, old_to_new_id, special_init_old_ids = build_pruned_tokenizer_and_mapping(
        base_model_name=args.model_name,
        train_texts=train_texts,
        target_base_vocab=args.vocab_size,
        special_tokens=special_tokens,
    )

    # Verify 100% lossless round-trip encoding on train + val
    val_texts = [p + t for p, t in (row_prompt_and_target(r, args.fmt) for r in val_rows[:100])]
    verify_tokenizer_roundtrip(tokenizer, train_texts[:300] + val_texts)
    tokenizer.save(args.out_dir / "tokenizer.json")

    # Load pretrained GPT-Neo model & adapt vocab
    base_model = AutoModelForCausalLM.from_pretrained(args.model_name)
    base_mem_stats = compute_model_memory_stats(base_model)
    base_model = adapt_gptneo_vocab(base_model, tokenizer, old_to_new_id, special_init_old_ids)

    is_hnet = args.arch == "hnet"
    if is_hnet:
        forced_ids = list(tokenizer.special_token_ids)
        model: torch.nn.Module = HNetAdaptedGPTNeo(
            pretrained_gptneo=base_model,
            target_compression=args.target_compression,
            ratio_loss_weight=args.ratio_loss_weight,
            forced_boundary_ids=forced_ids,
        )
    else:
        model = base_model

    model.to(device)
    adapted_mem_stats = compute_model_memory_stats(model)

    print(f"=== TinyTools SFT Run: {args.out_dir} ===")
    print(f"  Device:      {device}")
    print(f"  Base model:  {args.model_name} ({base_mem_stats['total_params']:,} params, {base_mem_stats['int4_mb']} MB INT4)")
    print(
        f"  Adapted:     arch={args.arch}, fmt={args.fmt}, vocab={tokenizer.vocab_size} "
        f"({adapted_mem_stats['total_params']:,} params, {adapted_mem_stats['int4_mb']} MB INT4, "
        f"emb={adapted_mem_stats['embedding_pct']}%)"
    )

    train_ds = ToolSFTDataset(train_rows, tokenizer, args.fmt, max_len=args.max_len)
    val_ds = ToolSFTDataset(val_rows, tokenizer, args.fmt, max_len=args.max_len)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val_ce = float("inf")
    history: List[Dict] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_ce = 0.0
        ep_steps = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if is_hnet:
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out["loss"]
                    ce = out["ce_loss"]
                else:
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out.loss
                    ce = out.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            ep_ce += float(ce.item())
            ep_steps += 1

        val_metrics = evaluate_loss(model, val_loader, device, is_hnet)
        rec = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(ep_steps, 1), 5),
            "train_ce": round(ep_ce / max(ep_steps, 1), 5),
            "val_ce": round(val_metrics["val_ce"], 5),
            "elapsed_s": round(time.time() - t0, 1),
        }
        if "val_compression" in val_metrics:
            rec["val_compression"] = round(val_metrics["val_compression"], 3)
        history.append(rec)

        improved = val_metrics["val_ce"] < best_val_ce
        if improved:
            best_val_ce = val_metrics["val_ce"]
            torch.save(model.state_dict(), args.out_dir / "best_model.pt")

        comp_str = f" | comp={rec['val_compression']:.2f}x" if "val_compression" in rec else ""
        mark = " *" if improved else ""
        print(
            f"  Epoch {epoch:2d}/{args.epochs} | train_ce={rec['train_ce']:.4f} | "
            f"val_ce={rec['val_ce']:.4f}{comp_str} | {rec['elapsed_s']:.1f}s{mark}"
        )

    config_out = {
        "model_name": args.model_name,
        "fmt": args.fmt,
        "vocab_size_requested": args.vocab_size,
        "vocab_size_actual": tokenizer.vocab_size,
        "arch": args.arch,
        "target_compression": args.target_compression,
        "ratio_loss_weight": args.ratio_loss_weight,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "augment_robust": bool(args.augment_robust),
        "augment_copy": bool(args.augment_copy),
        "best_val_ce": round(best_val_ce, 5),
        "total_train_time_s": round(time.time() - t0, 1),
        "base_memory": base_mem_stats,
        "adapted_memory": adapted_mem_stats,
    }
    (args.out_dir / "train_config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8")
    (args.out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint (val_ce={best_val_ce:.4f}) to {args.out_dir}")


if __name__ == "__main__":
    main()
