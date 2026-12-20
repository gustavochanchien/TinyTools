"""Tool schema, formatting (JSON vs. Compact Tool-Token DSL), parsing, and metrics
for TinyTools (CS388 Fall 2026 Final Project).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# 17 real physical/device-control intents from Amazon MASSIVE (en-US).
# All other MASSIVE intents serve as real human-written out-of-scope NO_TOOL negatives.
DEVICE_INTENTS: Tuple[str, ...] = (
    "iot_hue_lighton",
    "iot_hue_lightoff",
    "iot_hue_lightdim",
    "iot_hue_lightup",
    "iot_hue_lightchange",
    "iot_wemo_on",
    "iot_wemo_off",
    "iot_cleaning",
    "iot_coffee",
    "audio_volume_up",
    "audio_volume_down",
    "audio_volume_mute",
    "audio_volume_other",
    "alarm_set",
    "alarm_remove",
    "alarm_query",
    "datetime_query",
)

DEVICE_INTENT_SET = set(DEVICE_INTENTS)
NO_TOOL_LABEL = "NO_TOOL"

# Special structural tokens for the Compact Tool-Token DSL
CALL_START = "<CALL>"
CALL_END = "</CALL>"
NO_TOOL_TOK = "<NO_TOOL>"
END_TOK = "<END>"

# Word-position pointer tokens for extractive Span-Pointer Compact DSL (compact_ptr)
MAX_PTR_TOKENS = 40
PTR_TOKENS: Tuple[str, ...] = tuple(f"<P{i}>" for i in range(MAX_PTR_TOKENS))


def tool_to_token(tool_name: str) -> str:
    if tool_name == NO_TOOL_LABEL:
        return NO_TOOL_TOK
    return f"<TOOL:{tool_name}>"


def slot_to_token(slot_name: str) -> str:
    return f"<SLOT:{slot_name}>"


def ptr_to_token(idx: int) -> str:
    return f"<P{idx}>"


def token_semantic_phrase(token: str) -> str:
    """Human-readable phrase used to semantically initialize newly added special tokens."""
    if token == CALL_START:
        return "call tool"
    if token == CALL_END:
        return "end call"
    if token == NO_TOOL_TOK:
        return "no tool none"
    if token == END_TOK:
        return "end"
    if token.startswith("<P") and token.endswith(">") and token[2:-1].isdigit():
        return token[2:-1]
    if token.startswith("<TOOL:") and token.endswith(">"):
        name = token[len("<TOOL:") : -1]
        return name.replace("_", " ")
    if token.startswith("<SLOT:") and token.endswith(">"):
        name = token[len("<SLOT:") : -1]
        return name.replace("_", " ")
    return token


SLOT_PATTERN = re.compile(r"\[([^\[\]:]+?)\s*:\s*([^\[\]]+?)\]")


def parse_massive_annot_utt(annot_utt: str) -> List[Tuple[str, str]]:
    """Extract ordered (slot_key, slot_value) pairs from MASSIVE's annot_utt field.

    Example:
        "dim the [house_place : bedroom] lights to [change_amount : twenty percent]"
        -> [("house_place", "bedroom"), ("change_amount", "twenty percent")]
    """
    slots: List[Tuple[str, str]] = []
    for match in SLOT_PATTERN.finditer(annot_utt):
        key = match.group(1).strip()
        val = " ".join(match.group(2).strip().split())
        if key and val:
            slots.append((key, val))
    return slots


def canonicalize_args(slots: List[Tuple[str, str]]) -> Dict[str, str]:
    """Convert slot list into a deterministic key-sorted dict (joining duplicate keys if any)."""
    merged: Dict[str, List[str]] = {}
    for k, v in slots:
        k_norm = k.strip().lower()
        v_norm = " ".join(v.strip().lower().split())
        merged.setdefault(k_norm, []).append(v_norm)
    return {k: " ; ".join(merged[k]) for k in sorted(merged.keys())}


def format_prompt(utt: str) -> str:
    """Shared input prompt prefix for standard JSON / Compact formats."""
    return f"CMD: {utt.strip()}\nOUT: "


def format_prompt_ptr(utt: str) -> str:
    """Word-indexed prompt prefix for Span-Pointer Compact DSL (compact_ptr)."""
    words = utt.strip().split()
    tagged = [
        f"{ptr_to_token(i)} {w}" if i < MAX_PTR_TOKENS else w
        for i, w in enumerate(words)
    ]
    return f"CMD: {' '.join(tagged)}\nOUT: "


def find_word_span(
    words_lo: List[str],
    val: str,
    used_spans: Optional[List[Tuple[int, int]]] = None,
) -> Optional[Tuple[int, int]]:
    """Find exact contiguous whitespace-word span (start, end inclusive) of val in words_lo."""
    vw = val.strip().lower().split()
    if not vw:
        return None
    matches: List[Tuple[int, int]] = []
    limit = min(len(words_lo), MAX_PTR_TOKENS)
    for i in range(limit - len(vw) + 1):
        if words_lo[i : i + len(vw)] == vw:
            matches.append((i, i + len(vw) - 1))
    if not matches:
        return None
    if used_spans:
        for m in matches:
            if all(m[1] < u[0] or m[0] > u[1] for u in used_spans):
                return m
    return matches[0]


def format_target_json(tool: str, args: Dict[str, str]) -> str:
    """Standard verbose JSON tool-calling baseline format."""
    if tool == NO_TOOL_LABEL:
        payload = {"tool": NO_TOOL_LABEL, "args": {}}
    else:
        payload = {"tool": tool, "args": {k: args[k] for k in sorted(args.keys())}}
    return json.dumps(payload, ensure_ascii=True)


def format_target_compact(tool: str, args: Dict[str, str]) -> str:
    """Compact Tool-Token DSL format using dedicated atomic tool & slot tokens."""
    if tool == NO_TOOL_LABEL:
        return f"{NO_TOOL_TOK} {END_TOK}"
    parts = [CALL_START, tool_to_token(tool)]
    for k in sorted(args.keys()):
        parts.append(slot_to_token(k))
        parts.append(args[k])
    parts.append(CALL_END)
    parts.append(END_TOK)
    return " ".join(parts)


def format_target_compact_ptr(utt: str, tool: str, args: Dict[str, str]) -> str:
    """Span-Pointer Compact DSL emitting <SLOT:k> <Pi> <Pj> extractive word pointers."""
    if tool == NO_TOOL_LABEL:
        return f"{NO_TOOL_TOK} {END_TOK}"
    words_lo = [w.lower() for w in utt.strip().split()]
    used_spans: List[Tuple[int, int]] = []
    parts = [CALL_START, tool_to_token(tool)]
    for k in sorted(args.keys()):
        sub_vals = [sv.strip() for sv in args[k].split(" ; ") if sv.strip()]
        for sv in sub_vals:
            span = find_word_span(words_lo, sv, used_spans)
            parts.append(slot_to_token(k))
            if span is not None:
                used_spans.append(span)
                parts.append(ptr_to_token(span[0]))
                parts.append(ptr_to_token(span[1]))
            else:
                # Fallback to literal value if ever non-extractive
                parts.append(sv)
    parts.append(CALL_END)
    parts.append(END_TOK)
    return " ".join(parts)


@dataclass
class ParsedPrediction:
    valid_syntax: bool
    tool: Optional[str]
    args: Dict[str, str]
    raw: str


def parse_prediction_json(text: str) -> ParsedPrediction:
    """Strictly parse a JSON tool-call prediction."""
    raw = text.strip()
    # Stop at first newline if model continued generating
    first_line = raw.splitlines()[0].strip() if raw else ""
    try:
        obj = json.loads(first_line)
    except Exception:
        # Try extracting first {...} block as a fallback check? No—keep strict for syntax validity!
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)

    if not isinstance(obj, dict) or "tool" not in obj or "args" not in obj:
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
    tool = obj["tool"]
    args = obj["args"]
    if not isinstance(tool, str) or not isinstance(args, dict):
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)

    norm_args: Dict[str, str] = {}
    for k, v in args.items():
        if not isinstance(k, str):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        norm_args[k.strip().lower()] = " ".join(str(v).strip().lower().split())

    return ParsedPrediction(valid_syntax=True, tool=tool.strip(), args=norm_args, raw=raw)


COMPACT_TOKEN_RE = re.compile(r"(<CALL>|</CALL>|<NO_TOOL>|<END>|<TOOL:[^>]+>|<SLOT:[^>]+>)")


def parse_prediction_compact(text: str) -> ParsedPrediction:
    """Strictly parse a Compact Tool-Token DSL prediction."""
    raw = text.strip()
    # Truncate at <END> if present
    if END_TOK in raw:
        raw_use = raw.split(END_TOK, 1)[0].strip()
    else:
        raw_use = raw.splitlines()[0].strip() if raw else ""

    if raw_use == NO_TOOL_TOK:
        return ParsedPrediction(valid_syntax=True, tool=NO_TOOL_LABEL, args={}, raw=raw)

    pieces = [p.strip() for p in COMPACT_TOKEN_RE.split(raw_use) if p.strip()]
    if len(pieces) < 3:
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
    if pieces[0] != CALL_START or pieces[-1] != CALL_END:
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
    tool_tok = pieces[1]
    if not (tool_tok.startswith("<TOOL:") and tool_tok.endswith(">")):
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
    tool = tool_tok[len("<TOOL:") : -1].strip()

    body = pieces[2:-1]
    args: Dict[str, str] = {}
    i = 0
    while i < len(body):
        tok = body[i]
        if not (tok.startswith("<SLOT:") and tok.endswith(">")):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        slot_key = tok[len("<SLOT:") : -1].strip().lower()
        if i + 1 >= len(body):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        val_tok = body[i + 1]
        if COMPACT_TOKEN_RE.fullmatch(val_tok):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        args[slot_key] = " ".join(val_tok.strip().lower().split())
        i += 2

    return ParsedPrediction(valid_syntax=True, tool=tool, args=args, raw=raw)


COMPACT_PTR_TOKEN_RE = re.compile(
    r"(<CALL>|</CALL>|<NO_TOOL>|<END>|<TOOL:[^>]+>|<SLOT:[^>]+>|<P\d+>)"
)
PTR_RE = re.compile(r"^<P(\d+)>$")


def parse_prediction_compact_ptr(text: str, utt: str) -> ParsedPrediction:
    """Strictly parse a Span-Pointer Compact DSL prediction and resolve spans verbatim from utt."""
    raw = text.strip()
    if END_TOK in raw:
        raw_use = raw.split(END_TOK, 1)[0].strip()
    else:
        raw_use = raw.splitlines()[0].strip() if raw else ""

    if raw_use == NO_TOOL_TOK:
        return ParsedPrediction(valid_syntax=True, tool=NO_TOOL_LABEL, args={}, raw=raw)

    pieces = [p.strip() for p in COMPACT_PTR_TOKEN_RE.split(raw_use) if p.strip()]
    if len(pieces) < 3:
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
    if pieces[0] != CALL_START or pieces[-1] != CALL_END:
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
    tool_tok = pieces[1]
    if not (tool_tok.startswith("<TOOL:") and tool_tok.endswith(">")):
        return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
    tool = tool_tok[len("<TOOL:") : -1].strip()

    words = utt.strip().split()
    body = pieces[2:-1]
    merged: Dict[str, List[str]] = {}
    i = 0
    while i < len(body):
        tok = body[i]
        if not (tok.startswith("<SLOT:") and tok.endswith(">")):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        slot_key = tok[len("<SLOT:") : -1].strip().lower()
        if i + 2 >= len(body):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        m_start = PTR_RE.match(body[i + 1])
        m_end = PTR_RE.match(body[i + 2])
        if not (m_start and m_end):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        s_idx = int(m_start.group(1))
        e_idx = int(m_end.group(1))
        if not (0 <= s_idx <= e_idx < len(words)):
            return ParsedPrediction(valid_syntax=False, tool=None, args={}, raw=raw)
        val = " ".join(words[s_idx : e_idx + 1]).strip().lower()
        merged.setdefault(slot_key, []).append(val)
        i += 3

    args = {k: " ; ".join(merged[k]) for k in sorted(merged.keys())}
    return ParsedPrediction(valid_syntax=True, tool=tool, args=args, raw=raw)


def parse_prediction(text: str, fmt: str, utt: str = "") -> ParsedPrediction:
    if fmt == "json":
        return parse_prediction_json(text)
    if fmt == "compact":
        return parse_prediction_compact(text)
    if fmt == "compact_ptr":
        return parse_prediction_compact_ptr(text, utt)
    raise ValueError(f"Unknown format: {fmt}")


def score_prediction(
    pred: ParsedPrediction, gold_tool: str, gold_args: Dict[str, str]
) -> Dict[str, float]:
    """Compute per-example metrics."""
    syntax_valid = 1.0 if pred.valid_syntax else 0.0
    tool_correct = 1.0 if (pred.valid_syntax and pred.tool == gold_tool) else 0.0

    gold_items = set(gold_args.items())
    pred_items = set(pred.args.items()) if pred.valid_syntax else set()

    exact_args = 1.0 if (pred.valid_syntax and pred_items == gold_items) else 0.0
    exact_match = 1.0 if (tool_correct == 1.0 and exact_args == 1.0) else 0.0

    # Slot-level F1 (for examples that have args or predicted args)
    if not gold_items and not pred_items:
        arg_f1 = 1.0 if pred.valid_syntax else 0.0
    elif not gold_items or not pred_items:
        arg_f1 = 0.0
    else:
        tp = len(gold_items & pred_items)
        prec = tp / len(pred_items)
        rec = tp / len(gold_items)
        arg_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    is_gold_no_tool = gold_tool == NO_TOOL_LABEL
    false_trigger = 1.0 if (is_gold_no_tool and pred.tool != NO_TOOL_LABEL) else 0.0
    false_abstention = 1.0 if ((not is_gold_no_tool) and pred.tool == NO_TOOL_LABEL) else 0.0

    return {
        "syntax_valid": syntax_valid,
        "tool_acc": tool_correct,
        "arg_em": exact_args,
        "arg_f1": arg_f1,
        "exact_match": exact_match,
        "false_trigger": false_trigger,
        "false_abstention": false_abstention,
    }


def classify_error(pred: ParsedPrediction, gold_tool: str, gold_args: Dict[str, str]) -> str:
    """Categorize a prediction into an explicit error bucket for systematic error analysis."""
    if not pred.valid_syntax:
        return "syntax_error"
    if pred.tool == gold_tool and pred.args == gold_args:
        return "correct"
    if gold_tool == NO_TOOL_LABEL and pred.tool != NO_TOOL_LABEL:
        return "false_trigger"
    if gold_tool != NO_TOOL_LABEL and pred.tool == NO_TOOL_LABEL:
        return "false_abstention"
    if pred.tool != gold_tool:
        return "wrong_tool"
    # Tool is right, args differ
    gold_keys = set(gold_args.keys())
    pred_keys = set(pred.args.keys())
    if gold_keys != pred_keys:
        if len(pred_keys) < len(gold_keys):
            return "missing_arg"
        if len(pred_keys) > len(gold_keys):
            return "extra_arg"
        return "wrong_arg_key"
    return "wrong_arg_value"
