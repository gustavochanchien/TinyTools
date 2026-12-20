"""Download Amazon MASSIVE (en-US, Parquet) and construct clean TinyTools datasets:
  - data/train.jsonl
  - data/val.jsonl
  - data/test_clean.jsonl
  - data/test_asr_typo.jsonl  (deterministic ASR/character-noise challenge split)
  - data/schema_meta.json     (complete list of tool tokens & slot tokens from train split)

Every example stores:
  id, split, utt, tool, args, slice, prompt, target_json, target_compact
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from tool_schema import (
    CALL_END,
    CALL_START,
    DEVICE_INTENT_SET,
    END_TOK,
    NO_TOOL_LABEL,
    NO_TOOL_TOK,
    canonicalize_args,
    format_prompt,
    format_target_compact,
    format_target_json,
    parse_massive_annot_utt,
    slot_to_token,
    tool_to_token,
)


def perturb_asr_typo(text: str, rng: random.Random) -> str:
    """Apply deterministic, realistic edge-ASR / character-level perturbations:
    - drop apostrophes/punctuation
    - randomly apply 1-2 character edits (swap, delete, vowel typo) or merge/split a space
    Preserves numeric digits where possible so expected slot values remain fair or clearly measurable.
    """
    s = text.strip().lower()
    s = s.replace("'", "").replace(",", "").replace(".", "").replace("?", "")
    words = s.split()
    if not words:
        return s

    # Pick 1 or 2 words of length >= 4 (avoiding pure numbers) to perturb
    cand_indices = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    n_edits = min(len(cand_indices), rng.choice([1, 2]))
    edit_indices = rng.sample(cand_indices, n_edits) if n_edits > 0 else []

    for idx in edit_indices:
        w = words[idx]
        op = rng.choice(["swap", "delete", "duplicate"])
        pos = rng.randint(1, len(w) - 2)
        if op == "swap":
            w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
        elif op == "delete":
            w = w[:pos] + w[pos + 1 :]
        elif op == "duplicate":
            w = w[:pos] + w[pos] + w[pos:]
        words[idx] = w

    # Occasionally merge two adjacent words (30% chance) to stress BPE word-boundary sensitivity
    if len(words) >= 3 and rng.random() < 0.30:
        merge_idx = rng.randint(0, len(words) - 2)
        words[merge_idx] = words[merge_idx] + words[merge_idx + 1]
        del words[merge_idx + 1]

    return " ".join(words)


def assign_slice(tool: str, args: Dict[str, str]) -> str:
    if tool == NO_TOOL_LABEL:
        return "no_tool"
    n = len(args)
    if n == 0:
        return "no_arg"
    if n == 1:
        return "single_arg"
    return "multi_arg"


def build_split(
    hf_split,
    intent_names: List[str],
    split_name: str,
    no_tool_ratio: float,
    seed: int,
) -> List[Dict]:
    rng = random.Random(seed)
    device_rows: List[Dict] = []
    other_rows: List[Dict] = []

    for row in hf_split:
        intent_name = intent_names[row["intent"]] if isinstance(row["intent"], int) else str(row["intent"])
        if intent_name in DEVICE_INTENT_SET:
            slots = parse_massive_annot_utt(row["annot_utt"])
            args = canonicalize_args(slots)
            tool = intent_name
            device_rows.append(
                {
                    "id": str(row["id"]),
                    "split": split_name,
                    "utt": row["utt"].strip(),
                    "tool": tool,
                    "args": args,
                    "orig_intent": intent_name,
                }
            )
        else:
            other_rows.append(
                {
                    "id": str(row["id"]),
                    "split": split_name,
                    "utt": row["utt"].strip(),
                    "tool": NO_TOOL_LABEL,
                    "args": {},
                    "orig_intent": intent_name,
                }
            )

    # Sample out-of-scope NO_TOOL negatives proportionally (stratified across non-device intents)
    n_no_tool = min(len(other_rows), int(round(len(device_rows) * no_tool_ratio)))
    rng.shuffle(other_rows)
    selected_no_tool = other_rows[:n_no_tool]

    combined = device_rows + selected_no_tool
    rng.shuffle(combined)

    formatted: List[Dict] = []
    for ex in combined:
        ex_out = {
            "id": ex["id"],
            "split": split_name,
            "utt": ex["utt"],
            "tool": ex["tool"],
            "args": ex["args"],
            "orig_intent": ex["orig_intent"],
            "slice": assign_slice(ex["tool"], ex["args"]),
            "prompt": format_prompt(ex["utt"]),
            "target_json": format_target_json(ex["tool"], ex["args"]),
            "target_compact": format_target_compact(ex["tool"], ex["args"]),
        }
        formatted.append(ex_out)
    return formatted


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TinyTools datasets from Amazon MASSIVE.")
    parser.add_argument("--out_dir", type=Path, default=Path("data"))
    parser.add_argument("--no_tool_ratio", type=float, default=0.25, help="Ratio of NO_TOOL examples relative to device tool examples.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading AmazonScience/massive (en-US) via refs/convert/parquet...")
    base_url = "hf://datasets/AmazonScience/massive@refs/convert/parquet/en-US"
    ds = load_dataset(
        "parquet",
        data_files={
            "train": f"{base_url}/train/0000.parquet",
            "validation": f"{base_url}/validation/0000.parquet",
            "test": f"{base_url}/test/0000.parquet",
        },
    )
    intent_feature = ds["train"].features["intent"]
    intent_names = intent_feature.names if hasattr(intent_feature, "names") else []

    train_rows = build_split(ds["train"], intent_names, "train", args.no_tool_ratio, args.seed)
    val_rows = build_split(ds["validation"], intent_names, "val", args.no_tool_ratio, args.seed + 1)
    test_clean = build_split(ds["test"], intent_names, "test_clean", args.no_tool_ratio, args.seed + 2)

    # Build deterministic ASR/typo challenge set from test_clean
    rng_typo = random.Random(args.seed + 99)
    test_asr: List[Dict] = []
    for ex in test_clean:
        noisy_utt = perturb_asr_typo(ex["utt"], rng_typo)
        ex_noisy = dict(ex)
        ex_noisy["split"] = "test_asr_typo"
        ex_noisy["utt_clean"] = ex["utt"]
        ex_noisy["utt"] = noisy_utt
        ex_noisy["prompt"] = format_prompt(noisy_utt)
        test_asr.append(ex_noisy)

    # Collect all tool and slot tokens strictly from train split (preventing test leakage)
    train_tools = sorted({ex["tool"] for ex in train_rows if ex["tool"] != NO_TOOL_LABEL})
    train_slots = sorted({k for ex in train_rows for k in ex["args"].keys()})
    special_tokens = (
        [CALL_START, CALL_END, NO_TOOL_TOK, END_TOK]
        + [tool_to_token(t) for t in train_tools]
        + [slot_to_token(s) for s in train_slots]
    )

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)
    write_jsonl(args.out_dir / "test_clean.jsonl", test_clean)
    write_jsonl(args.out_dir / "test_asr_typo.jsonl", test_asr)

    meta = {
        "dataset": "AmazonScience/massive (en-US, refs/convert/parquet)",
        "no_tool_ratio": args.no_tool_ratio,
        "seed": args.seed,
        "num_train": len(train_rows),
        "num_val": len(val_rows),
        "num_test_clean": len(test_clean),
        "num_test_asr_typo": len(test_asr),
        "tools": train_tools,
        "slots": train_slots,
        "special_tokens": special_tokens,
        "slice_counts": {
            "train": dict(Counter(ex["slice"] for ex in train_rows)),
            "val": dict(Counter(ex["slice"] for ex in val_rows)),
            "test_clean": dict(Counter(ex["slice"] for ex in test_clean)),
        },
        "tool_counts_train": dict(Counter(ex["tool"] for ex in train_rows)),
    }
    (args.out_dir / "schema_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nDataset summary:")
    for name, rows in [("train", train_rows), ("val", val_rows), ("test_clean", test_clean)]:
        slices = dict(Counter(ex["slice"] for ex in rows))
        print(f"  {name:12s}: {len(rows):5d} examples | slices={slices}")
    print(f"  Tools ({len(train_tools)}): {train_tools}")
    print(f"  Slots ({len(train_slots)}): {train_slots}")
    print(f"  Total special tokens: {len(special_tokens)}")
    print("\nSample train example:")
    s0 = next(ex for ex in train_rows if ex["slice"] == "multi_arg")
    print("  PROMPT: ", repr(s0["prompt"]))
    print("  JSON:   ", s0["target_json"])
    print("  COMPACT:", s0["target_compact"])


if __name__ == "__main__":
    main()
