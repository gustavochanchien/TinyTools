"""Leak-free, byte-safe vocabulary pruning and semantic tool-token initialization
for GPT-2 / GPT-Neo (TinyStories) models.

Key guarantees:
  1. Pruning statistics are computed strictly on the training split.
  2. All 256 single-byte GPT-2 BPE tokens + <|endoftext|> are ALWAYS retained,
     ensuring 100% lossless round-trip encoding/decoding with ZERO <unk> tokens
     for any vocabulary size V in {50257, 4096, 2048, 256}.
  3. Newly added compact tool/slot special tokens are initialized from the mean
     pretrained embedding of their English words.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from tool_schema import token_semantic_phrase


def _get_pairs(word: Tuple[str, ...]) -> Set[Tuple[str, str]]:
    pairs: Set[Tuple[str, str]] = set()
    if len(word) < 2:
        return pairs
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


class PrunedByteBPETokenizer:
    """Lossless byte-level BPE tokenizer supporting:
      - full GPT-2 vocab (50,257),
      - merge-closed pruned BPE vocabs (e.g., 4,096 or 2,048),
      - pure 256-byte tokenizer-free mode (V=256),
      - optional atomic special tokens (e.g., <CALL>, <TOOL:...>, <SLOT:...>).
    """

    def __init__(
        self,
        encoder: Dict[str, int],
        bpe_ranks: Dict[Tuple[str, str], int],
        byte_encoder: Dict[int, str],
        byte_decoder: Dict[str, int],
        eos_token: str = "<|endoftext|>",
        special_tokens: Optional[Sequence[str]] = None,
    ) -> None:
        self.encoder = dict(encoder)
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(bpe_ranks)
        self.byte_encoder = {int(k): v for k, v in byte_encoder.items()}
        self.byte_decoder = {k: int(v) for k, v in byte_decoder.items()}
        self.eos_token = eos_token
        self.eos_token_id = self.encoder[eos_token]
        self.pad_token = eos_token
        self.pad_token_id = self.eos_token_id

        self.special_tokens: List[str] = list(special_tokens) if special_tokens else []
        self.special_token_set = set(self.special_tokens)
        self.special_token_ids = {self.encoder[t] for t in self.special_tokens}

        # Standard GPT-2 pre-tokenization pattern (pure regex, no external `regex` dep needed)
        self._pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
        )

        # Regex for splitting out exact special tokens before BPE
        all_atomic = [self.eos_token] + sorted(self.special_tokens, key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(t) for t in all_atomic) + ")")
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)

    def _bpe(self, token: str) -> Tuple[str, ...]:
        if not self.bpe_ranks or len(token) <= 1:
            return tuple(token)
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached

        word = tuple(token)
        pairs = _get_pairs(word)
        while pairs:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)

        self._bpe_cache[token] = word
        return word

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        parts = self._special_re.split(text)
        for part in parts:
            if not part:
                continue
            if part == self.eos_token or part in self.special_token_set:
                ids.append(self.encoder[part])
                continue
            if not self.bpe_ranks:
                # Pure 256-byte mode: map every raw UTF-8 byte directly to its byte token
                for b in part.encode("utf-8"):
                    ids.append(self.encoder[self.byte_encoder[b]])
            else:
                for chunk in self._pat.findall(part):
                    encoded_chunk = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
                    for bpe_tok in self._bpe(encoded_chunk):
                        ids.append(self.encoder[bpe_tok])
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Sequence[int], skip_eos: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            tid_int = int(tid)
            tok = self.decoder.get(tid_int, "")
            if tid_int == self.eos_token_id:
                flush_bytes()
                if not skip_eos:
                    out_parts.append(self.eos_token)
                continue
            if tok in self.special_token_set:
                flush_bytes()
                out_parts.append(tok)
                continue
            for ch in tok:
                if ch in self.byte_decoder:
                    byte_buf.append(self.byte_decoder[ch])
        flush_bytes()
        return "".join(out_parts)

    def id_to_display_token(self, tid: int) -> str:
        """Human-readable representation of a single token ID (for boundary visualizations)."""
        tok = self.decoder[int(tid)]
        if tok == self.eos_token or tok in self.special_token_set:
            return tok
        raw = bytes(self.byte_decoder[ch] for ch in tok if ch in self.byte_decoder)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "encoder": self.encoder,
            "bpe_ranks": [[a, b, r] for (a, b), r in sorted(self.bpe_ranks.items(), key=lambda x: x[1])],
            "byte_encoder": {str(k): v for k, v in self.byte_encoder.items()},
            "byte_decoder": self.byte_decoder,
            "eos_token": self.eos_token,
            "special_tokens": self.special_tokens,
        }
        path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PrunedByteBPETokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        bpe_ranks = {(a, b): int(r) for a, b, r in payload["bpe_ranks"]}
        return cls(
            encoder=payload["encoder"],
            bpe_ranks=bpe_ranks,
            byte_encoder={int(k): v for k, v in payload["byte_encoder"].items()},
            byte_decoder=payload["byte_decoder"],
            eos_token=payload["eos_token"],
            special_tokens=payload["special_tokens"],
        )


def gpt2_bytes_to_unicode() -> Dict[int, str]:
    """Exact OpenAI GPT-2 byte-to-unicode mapping (256 printable chars, 1-to-1 with bytes 0..255)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _extract_gpt2_vocab_and_merges(
    base_model_name: str,
) -> Tuple[Dict[str, int], Dict[Tuple[str, str], int], str, object]:
    """Version-proof extraction of GPT-2 vocab & BPE merge ranks across transformers v4 & v5."""
    base_tok = AutoTokenizer.from_pretrained(base_model_name)
    eos_token = base_tok.eos_token or "<|endoftext|>"

    if hasattr(base_tok, "backend_tokenizer"):
        state = json.loads(base_tok.backend_tokenizer.to_str())
        model_cfg = state["model"]
        base_encoder: Dict[str, int] = {k: int(v) for k, v in model_cfg["vocab"].items()}
        # Include any added tokens (such as <|endoftext|>)
        for tok_str, tid in base_tok.get_vocab().items():
            if tok_str not in base_encoder:
                base_encoder[tok_str] = int(tid)
        raw_merges = model_cfg.get("merges", [])
        base_bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, item in enumerate(raw_merges):
            if isinstance(item, str):
                a, b = item.split(" ", 1)
            else:
                a, b = item[0], item[1]
            base_bpe_ranks[(a, b)] = rank
        return base_encoder, base_bpe_ranks, eos_token, base_tok

    # Fallback for legacy slow GPT2Tokenizer
    base_encoder = dict(base_tok.get_vocab())
    base_bpe_ranks = dict(base_tok.bpe_ranks)
    return base_encoder, base_bpe_ranks, eos_token, base_tok


def build_pruned_tokenizer_and_mapping(
    base_model_name: str,
    train_texts: Iterable[str],
    target_base_vocab: int,
    special_tokens: Sequence[str] = (),
) -> Tuple[PrunedByteBPETokenizer, Dict[int, int], Dict[str, List[int]]]:
    """Build a leak-free, byte-safe pruned tokenizer from a pretrained GPT-2/GPT-Neo tokenizer.

    Args:
        base_model_name: HuggingFace model ID (e.g., "roneneldan/TinyStories-8M").
        train_texts: Training-only text corpus used to rank BPE tokens by frequency.
        target_base_vocab: Desired base vocabulary size before adding special tokens.
            Use 50257 for full BPE, 4096 / 2048 for pruned BPE, or 256 for pure byte-level.
        special_tokens: Optional domain/tool special tokens to append.

    Returns:
        tokenizer: PrunedByteBPETokenizer
        old_to_new_id: mapping from original base token ID -> new token ID (for weight slicing)
        special_init_old_ids: mapping from special token -> original base token IDs of its
            English semantic phrase (for semantic embedding initialization).
    """
    base_encoder, base_bpe_ranks, eos_token, base_tok = _extract_gpt2_vocab_and_merges(base_model_name)
    base_decoder: Dict[int, str] = {v: k for k, v in base_encoder.items()}
    byte_encoder: Dict[int, str] = gpt2_bytes_to_unicode()
    byte_decoder: Dict[str, int] = {v: k for k, v in byte_encoder.items()}

    # 1. Always keep all 256 single-byte tokens + EOS
    single_byte_tokens = set(byte_encoder.values())
    mandatory: Set[str] = set(single_byte_tokens) | {eos_token}

    # Build parent lookup from BPE merges: merged_tok -> (left, right)
    parents: Dict[str, Tuple[str, str]] = {}
    for (a, b), _rank in sorted(base_bpe_ranks.items(), key=lambda x: x[1]):
        merged = a + b
        if merged not in parents:
            parents[merged] = (a, b)

    def closure(tok: str) -> Set[str]:
        needed: Set[str] = set()
        stack = [tok]
        while stack:
            cur = stack.pop()
            if cur in needed or cur in mandatory:
                continue
            needed.add(cur)
            if cur in parents:
                a, b = parents[cur]
                stack.append(a)
                stack.append(b)
        return needed

    if target_base_vocab >= len(base_encoder):
        kept_tokens = set(base_encoder.keys())
    elif target_base_vocab <= 256:
        kept_tokens = set(mandatory)
    else:
        # Count base BPE token frequencies strictly on train_texts
        counts: Counter = Counter()
        for txt in train_texts:
            for tid in base_tok.encode(txt):
                tok_str = base_decoder[tid]
                if tok_str not in mandatory:
                    counts[tok_str] += 1

        kept_tokens = set(mandatory)
        # First add frequent training tokens with full merge closure
        for tok_str, _freq in counts.most_common():
            add_set = closure(tok_str) - kept_tokens
            if len(kept_tokens) + len(add_set) <= target_base_vocab:
                kept_tokens.update(add_set)
            if len(kept_tokens) >= target_base_vocab:
                break

        # If training corpus had fewer unique BPE tokens than target_base_vocab,
        # backfill in canonical BPE merge order (earliest / most common English merges first)
        if len(kept_tokens) < target_base_vocab:
            for (a, b), _rank in sorted(base_bpe_ranks.items(), key=lambda x: x[1]):
                merged = a + b
                if merged in kept_tokens:
                    continue
                if a in kept_tokens and b in kept_tokens:
                    kept_tokens.add(merged)
                if len(kept_tokens) >= target_base_vocab:
                    break

    # Filter merges to only those whose inputs and output are all kept
    if target_base_vocab <= 256:
        kept_merges: Dict[Tuple[str, str], int] = {}
    else:
        kept_merges = {
            (a, b): r
            for (a, b), r in base_bpe_ranks.items()
            if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens
        }

    # Assign deterministic new IDs ordered by original ID
    kept_sorted = sorted(kept_tokens, key=lambda t: base_encoder[t])
    new_encoder: Dict[str, int] = {}
    old_to_new_id: Dict[int, int] = {}
    for new_id, tok_str in enumerate(kept_sorted):
        new_encoder[tok_str] = new_id
        old_to_new_id[base_encoder[tok_str]] = new_id

    # Append special tokens & record their semantic initialization IDs from base_tok
    special_init_old_ids: Dict[str, List[int]] = {}
    clean_specials: List[str] = []
    for sp in special_tokens:
        if sp in new_encoder:
            continue
        new_encoder[sp] = len(new_encoder)
        clean_specials.append(sp)
        phrase = token_semantic_phrase(sp)
        init_ids = base_tok.encode(" " + phrase)
        if not init_ids:
            init_ids = [base_encoder[eos_token]]
        special_init_old_ids[sp] = init_ids

    pruned_tok = PrunedByteBPETokenizer(
        encoder=new_encoder,
        bpe_ranks=kept_merges,
        byte_encoder=byte_encoder,
        byte_decoder=byte_decoder,
        eos_token=eos_token,
        special_tokens=clean_specials,
    )
    return pruned_tok, old_to_new_id, special_init_old_ids


def adapt_gptneo_vocab(
    model: AutoModelForCausalLM,
    tokenizer: PrunedByteBPETokenizer,
    old_to_new_id: Dict[int, int],
    special_init_old_ids: Dict[str, List[int]],
) -> AutoModelForCausalLM:
    """Slice pretrained GPT-Neo embeddings/LM head to the pruned vocabulary and
    semantically initialize any newly added tool/slot tokens.
    """
    old_wte: torch.Tensor = model.transformer.wte.weight.detach().clone()
    d_model = old_wte.shape[1]
    new_v = tokenizer.vocab_size

    new_wte = torch.empty((new_v, d_model), dtype=old_wte.dtype, device=old_wte.device)
    # Copy preserved pretrained rows
    for old_id, new_id in old_to_new_id.items():
        new_wte[new_id] = old_wte[old_id]

    # Semantically initialize added special tokens from mean of their English phrase embeddings
    for sp, init_old_ids in special_init_old_ids.items():
        new_id = tokenizer.encoder[sp]
        new_wte[new_id] = old_wte[init_old_ids].mean(dim=0)

    emb_layer = nn.Embedding(new_v, d_model, dtype=old_wte.dtype, device=old_wte.device)
    emb_layer.weight.data.copy_(new_wte)
    model.transformer.wte = emb_layer

    lm_head = nn.Linear(d_model, new_v, bias=False, dtype=old_wte.dtype, device=old_wte.device)
    model.lm_head = lm_head
    model.config.vocab_size = new_v
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.tie_weights()
    return model


def compute_model_memory_stats(model: nn.Module) -> Dict[str, float]:
    """Accurately count unique parameters (respecting weight tying) and estimate
    deployment footprint at FP32, FP16, INT8, and group-64 INT4 (MB).
    """
    seen_ptrs: Set[int] = set()
    total_params = 0
    emb_params = 0

    for name, p in model.named_parameters():
        ptr = p.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        n = p.numel()
        total_params += n
        if "wte" in name or "byte_emb" in name or "lm_head" in name:
            emb_params += n

    non_emb_params = total_params - emb_params
    mb = 1024.0 * 1024.0

    # Group-64 INT4 stores 0.5 byte/weight + 1 FP16 scale (2 bytes) per 64 weights = 0.53125 bytes/param
    int4_bytes_per_param = 0.5 + (2.0 / 64.0)

    return {
        "total_params": int(total_params),
        "embedding_params": int(emb_params),
        "non_embedding_params": int(non_emb_params),
        "embedding_pct": round(100.0 * emb_params / max(total_params, 1), 2),
        "fp32_mb": round(total_params * 4.0 / mb, 3),
        "fp16_mb": round(total_params * 2.0 / mb, 3),
        "int8_mb": round(total_params * 1.0 / mb, 3),
        "int4_mb": round(total_params * int4_bytes_per_param / mb, 3),
    }


def verify_tokenizer_roundtrip(tokenizer: PrunedByteBPETokenizer, texts: Sequence[str]) -> None:
    """Assert 100% lossless round-trip encode -> decode on a corpus."""
    for i, s in enumerate(texts):
        ids = tokenizer.encode(s)
        dec = tokenizer.decode(ids)
        if dec != s:
            raise AssertionError(
                f"Tokenizer round-trip mismatch at index {i}:\n  ORIG: {s!r}\n  DEC:  {dec!r}"
            )
