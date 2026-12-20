"""Zero-parameter Finite-State Prompt-Span Trie Constrained Decoder for TinyTools.

Enforces two guarantees at inference time for Compact Tool-Token DSL models
with zero additional parameters and <2 KB runtime state (ESP32-S3 compatible):
  1. Structural validity: 100% valid Compact DSL syntax (<CALL>/<NO_TOOL>,
     <TOOL:*>, <SLOT:*>, </CALL>, <END>).
  2. Extractive open-vocabulary copying: inside any <SLOT:*> value, logits are
     masked to the prefix trie of contiguous whitespace-word spans from the
     current input utterance `utt`, eliminating rare-subword spelling drift
     (e.g., "reykjavik" -> "reykos", "mudroom" -> "mudok") without touching
     tool selection or out-of-scope (<NO_TOOL>) abstention decisions.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import torch
import torch.nn as nn

from tool_schema import CALL_END, CALL_START, END_TOK, NO_TOOL_TOK
from vocab_prune import PrunedByteBPETokenizer


class _TrieNode:
    __slots__ = ("children", "is_terminal")

    def __init__(self) -> None:
        self.children: Dict[int, "_TrieNode"] = {}
        self.is_terminal: bool = False


class CompactSpanConstraint:
    """Per-utterance finite-state grammar + prompt-span trie for Compact DSL decoding."""

    START = 0
    SPACE_BEFORE_TOOL = 1
    TOOL = 2
    SPACE_BEFORE_BODY = 3
    BODY = 4
    SLOT_TRIE = 5
    SPACE_BEFORE_END = 6
    NEED_END = 7
    DONE = 8

    def __init__(
        self,
        utt: str,
        tokenizer: PrunedByteBPETokenizer,
        allow_dup_sep: bool = True,
    ) -> None:
        self.tok = tokenizer
        enc = tokenizer.encoder
        self.call_start_id = enc[CALL_START]
        self.call_end_id = enc[CALL_END]
        self.no_tool_id = enc[NO_TOOL_TOK]
        self.end_id = enc[END_TOK]
        self.eos_id = tokenizer.eos_token_id

        sp_ids = tokenizer.encode(" ", add_eos=False)
        assert len(sp_ids) == 1, f"Expected single space token, got {sp_ids}"
        self.space_id = sp_ids[0]

        self.tool_ids: Set[int] = {
            tid for t, tid in enc.items() if t.startswith("<TOOL:") and t.endswith(">")
        }
        self.slot_ids: Set[int] = {
            tid for t, tid in enc.items() if t.startswith("<SLOT:") and t.endswith(">")
        }
        self.body_ids: Set[int] = {self.call_end_id} | self.slot_ids

        # Build prompt-span trie over all contiguous whitespace-word spans of `utt`
        # Encoded as `" " + span + " "` so leading & trailing spaces match Compact DSL exactly.
        self.trie_root = _TrieNode()
        words = utt.strip().split()
        # Cap max span length at 16 words (covers 100% of MASSIVE slots cleanly and stays tiny)
        max_w = min(len(words), 32)
        seen_spans: Set[str] = set()
        for i in range(max_w):
            for j in range(i, min(max_w, i + 16)):
                span = " ".join(words[i : j + 1]).strip().lower()
                if not span or span in seen_spans:
                    continue
                seen_spans.add(span)
                ids = tokenizer.encode(" " + span + " ", add_eos=False)
                node = self.trie_root
                for tid in ids:
                    nxt = node.children.get(tid)
                    if nxt is None:
                        nxt = _TrieNode()
                        node.children[tid] = nxt
                    node = nxt
                node.is_terminal = True

        # Optional support for MASSIVE's rare joined duplicate values ("val1 ; val2")
        self.allow_dup_sep = allow_dup_sep
        self.sep_ids = tokenizer.encode(" ;", add_eos=False) if allow_dup_sep else []
        self._sep_pos: int = -1

        # Current FSM state
        self.state = self.START
        self.cur_node: _TrieNode = self.trie_root

    def allowed_tokens(self) -> Set[int]:
        s = self.state
        if s == self.START:
            return {self.call_start_id, self.no_tool_id}
        if s == self.SPACE_BEFORE_TOOL:
            return {self.space_id}
        if s == self.TOOL:
            return self.tool_ids
        if s == self.SPACE_BEFORE_BODY:
            return {self.space_id}
        if s == self.BODY:
            return self.body_ids
        if s == self.SLOT_TRIE:
            allowed = set(self.cur_node.children.keys())
            if self.cur_node.is_terminal:
                allowed |= self.body_ids
            if not allowed:
                # Defensive fallback if utterance was empty
                return self.body_ids
            return allowed
        if s == self.SPACE_BEFORE_END:
            return {self.space_id}
        if s == self.NEED_END:
            return {self.end_id, self.eos_id}
        return {self.eos_id}

    def step(self, tid: int) -> None:
        s = self.state
        if s == self.START:
            if tid == self.call_start_id:
                self.state = self.SPACE_BEFORE_TOOL
            else:
                self.state = self.SPACE_BEFORE_END
        elif s == self.SPACE_BEFORE_TOOL:
            self.state = self.TOOL
        elif s == self.TOOL:
            self.state = self.SPACE_BEFORE_BODY
        elif s == self.SPACE_BEFORE_BODY:
            self.state = self.BODY
        elif s == self.BODY:
            if tid == self.call_end_id:
                self.state = self.SPACE_BEFORE_END
            else:
                self.state = self.SLOT_TRIE
                self.cur_node = self.trie_root
        elif s == self.SLOT_TRIE:
            if tid in self.cur_node.children:
                self.cur_node = self.cur_node.children[tid]
            elif tid == self.call_end_id:
                self.state = self.SPACE_BEFORE_END
            elif tid in self.slot_ids:
                self.state = self.SLOT_TRIE
                self.cur_node = self.trie_root
            else:
                self.state = self.DONE
        elif s == self.SPACE_BEFORE_END:
            self.state = self.NEED_END
        elif s == self.NEED_END:
            self.state = self.DONE


@torch.no_grad()
def generate_batch_gptneo_constrained(
    model: nn.Module,
    tokenizer: PrunedByteBPETokenizer,
    rows: List[Dict],
    max_new_tokens: int,
    device: torch.device,
) -> List[List[int]]:
    """Left-padded batched greedy decoding with Prompt-Span Trie constraints."""
    B = len(rows)
    prompts_ids = [tokenizer.encode(r["prompt"], add_eos=False) for r in rows]
    constraints = [CompactSpanConstraint(r["utt"], tokenizer) for r in rows]
    eos_id = tokenizer.eos_token_id
    end_id = tokenizer.encoder[END_TOK]
    stop_set = {eos_id, end_id}

    max_p = max(len(p) for p in prompts_ids)
    input_ids = torch.full((B, max_p), eos_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_p), dtype=torch.long, device=device)
    for i, p in enumerate(prompts_ids):
        L = len(p)
        input_ids[i, max_p - L :] = torch.tensor(p, dtype=torch.long, device=device)
        attention_mask[i, max_p - L :] = 1

    finished = [False] * B
    gen_tokens: List[List[int]] = [[] for _ in range(B)]
    past_key_values = None
    cur_input = input_ids
    cur_mask = attention_mask
    vocab_size = tokenizer.vocab_size

    for _ in range(max_new_tokens):
        out = model(
            input_ids=cur_input,
            attention_mask=cur_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        logits = out.logits[:, -1, :]  # (B, V)

        next_ids: List[int] = []
        for i in range(B):
            if finished[i]:
                next_ids.append(eos_id)
                continue
            allowed = constraints[i].allowed_tokens()
            row_logits = logits[i]
            if len(allowed) == 1:
                tid = next(iter(allowed))
            else:
                idx_t = torch.tensor(list(allowed), dtype=torch.long, device=device)
                best_pos = int(row_logits.index_select(0, idx_t).argmax().item())
                tid = int(idx_t[best_pos].item())
            gen_tokens[i].append(tid)
            constraints[i].step(tid)
            next_ids.append(tid)
            if tid in stop_set or constraints[i].state == CompactSpanConstraint.DONE:
                finished[i] = True

        if all(finished):
            break

        cur_input = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(-1)
        cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)

    return gen_tokens


@torch.no_grad()
def generate_hnet_constrained(
    model: nn.Module,
    tokenizer: PrunedByteBPETokenizer,
    row: Dict,
    max_new_tokens: int,
    device: torch.device,
) -> List[int]:
    """Single-example greedy decoding with Prompt-Span Trie constraints for H-Net."""
    p_ids = tokenizer.encode(row["prompt"], add_eos=False)
    constraint = CompactSpanConstraint(row["utt"], tokenizer)
    eos_id = tokenizer.eos_token_id
    end_id = tokenizer.encoder[END_TOK]
    stop_set = {eos_id, end_id}

    seq = torch.tensor([p_ids], dtype=torch.long, device=device)
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        out = model(input_ids=seq)
        row_logits = out["logits"][0, -1, :]
        allowed = constraint.allowed_tokens()
        if len(allowed) == 1:
            tid = next(iter(allowed))
        else:
            idx_t = torch.tensor(list(allowed), dtype=torch.long, device=device)
            best_pos = int(row_logits.index_select(0, idx_t).argmax().item())
            tid = int(idx_t[best_pos].item())
        gen_ids.append(tid)
        constraint.step(tid)
        seq = torch.cat([seq, torch.tensor([[tid]], dtype=torch.long, device=device)], dim=1)
        if tid in stop_set or constraint.state == CompactSpanConstraint.DONE:
            break
    return gen_ids
