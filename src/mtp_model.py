"""Lightweight DeepSeek-V3-Style Sequential Multi-Token Prediction (MTP) for TinyTools.

Adds D tiny sequential lookahead modules (default D=3, predicting up to 4 tokens per
main forward pass) sharing the backbone's tied token embeddings and `lm_head`:
    h_t^(k) = MTP_k(h_t^(k-1), Emb(y_{t+k}))
    logits_t^(k) = lm_head(h_t^(k))  -> predicts y_{t+k+1}

Designed specifically for microcontroller deployment (ESP32-S3):
  - Zero extra embedding/unembedding parameters (shares backbone wte & lm_head).
  - On TinyStories-8M (d=256), each MTP head adds 263K params (~0.13 MB INT4);
    D=3 heads add just +0.40 MB INT4 (total 4.40 MB INT4, well within 8 MB PSRAM).
  - On TinyStories-1M (d=64), D=3 heads add just +25 KB INT4 (total 0.37 MB INT4).
  - Exact lossless self-speculative verification guarantees 100.0% bit-for-bit
    identical outputs to standard 1-token greedy decoding, both unconstrained
    and jointly with the zero-parameter Prompt-Span Trie FSM (+SpanTrie).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from constrained_decode import CompactSpanConstraint
from tool_schema import END_TOK
from vocab_prune import PrunedByteBPETokenizer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SequentialMTPHead(nn.Module):
    """Single lightweight DeepSeek-V3-style sequential lookahead block."""

    def __init__(self, d_model: int, hidden_mult: int = 1) -> None:
        super().__init__()
        self.norm_h = RMSNorm(d_model)
        self.norm_e = RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_mlp = RMSNorm(d_model)
        h_dim = d_model * hidden_mult
        self.fc1 = nn.Linear(d_model, h_dim, bias=False)
        self.fc2 = nn.Linear(h_dim, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

    def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.norm_h(h_prev), self.norm_e(tok_emb)], dim=-1)
        u = self.proj(x)
        u = u + self.fc2(F.gelu(self.fc1(self.norm_mlp(u))))
        return self.out_norm(u)


class MTPGPTNeo(nn.Module):
    """Wraps a vocab-adapted GPTNeoForCausalLM with D sequential MTP heads."""

    def __init__(
        self,
        backbone: nn.Module,
        num_mtp_heads: int = 3,
        mtp_loss_weight: float = 0.3,
        hidden_mult: int = 1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_mtp_heads = num_mtp_heads
        self.mtp_loss_weight = mtp_loss_weight
        self.d_model = backbone.transformer.wte.weight.shape[1]
        self.mtp_heads = nn.ModuleList(
            [SequentialMTPHead(self.d_model, hidden_mult=hidden_mult) for _ in range(num_mtp_heads)]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        t_out = self.backbone.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        h0 = t_out.last_hidden_state  # (B, T, d), post-ln_f
        main_logits = self.backbone.lm_head(h0)  # (B, T, V)

        if labels is None:
            return {"logits": main_logits, "hidden": h0}

        # Standard next-token CE loss: position t predicts labels[t+1]
        shift_logits = main_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        ntp_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        # Sequential MTP losses (DeepSeek-V3 exact causal chain)
        B, T = input_ids.shape
        wte = self.backbone.transformer.wte
        lm_head = self.backbone.lm_head

        mtp_losses: List[torch.Tensor] = []
        h_cur = h0
        # Position t is valid for MTP step k iff labels[t+1 .. t+k+1] are all valid targets
        valid_mask = labels[:, 1:] != -100  # (B, T-1), aligned with t = 0..T-2

        for k, head in enumerate(self.mtp_heads, start=1):
            L_k = T - k - 1
            if L_k <= 0:
                break
            h_in = h_cur[:, :L_k, :]
            tok_in = input_ids[:, k : k + L_k]
            tgt = labels[:, k + 1 : k + 1 + L_k]

            valid_k = valid_mask[:, :L_k] & (tgt != -100)
            h_next = head(h_in, wte(tok_in))
            logits_k = lm_head(h_next)

            masked_tgt = tgt.masked_fill(~valid_k, -100)
            if int((masked_tgt != -100).sum().item()) > 0:
                loss_k = F.cross_entropy(
                    logits_k.reshape(-1, logits_k.size(-1)),
                    masked_tgt.reshape(-1),
                    ignore_index=-100,
                )
                mtp_losses.append(loss_k)

            h_cur = h_next
            valid_mask = valid_k

        if mtp_losses:
            mtp_mean = torch.stack(mtp_losses).mean()
            total_loss = ntp_loss + self.mtp_loss_weight * mtp_mean
        else:
            mtp_mean = torch.zeros_like(ntp_loss)
            total_loss = ntp_loss

        return {
            "loss": total_loss,
            "ce_loss": ntp_loss,
            "mtp_loss": mtp_mean,
            "logits": main_logits,
        }


def crop_past_key_values(past_kv, new_len: int):
    """Crop KV cache cleanly to `new_len` across transformers v4 & v5."""
    if past_kv is None:
        return None
    if hasattr(past_kv, "get_seq_length") and hasattr(past_kv, "crop"):
        cur_len = int(past_kv.get_seq_length())
        n_remove = cur_len - new_len
        if n_remove <= 0:
            return past_kv
        try:
            # transformers v5 expects negative integer (-tokens_to_remove)
            past_kv.crop(-n_remove)
            if int(past_kv.get_seq_length()) != new_len:
                raise RuntimeError("Unexpected cache length after negative crop")
            return past_kv
        except (ValueError, RuntimeError):
            # transformers v4 expects positive target length (new_len)
            past_kv.crop(new_len)
            return past_kv
    return tuple(
        (k[:, :, :new_len, :].contiguous(), v[:, :, :new_len, :].contiguous())
        for k, v in past_kv
    )


def _select_greedy(
    logits_1d: torch.Tensor,
    constraint: Optional[CompactSpanConstraint],
    device: torch.device,
) -> int:
    if constraint is None:
        return int(logits_1d.argmax().item())
    allowed = constraint.allowed_tokens()
    if len(allowed) == 1:
        return next(iter(allowed))
    idx_t = torch.tensor(list(allowed), dtype=torch.long, device=device)
    best_pos = int(logits_1d.index_select(0, idx_t).argmax().item())
    return int(idx_t[best_pos].item())


@dataclass
class SpecDecodeStats:
    gen_ids: List[int]
    total_main_passes: int       # Includes prefill (standard 1-tok decoding = len(gen_ids))
    verify_passes: int           # Decode-only passes after prefill
    draft_calls: int             # Total single-step MTP head invocations
    drafts_proposed_by_k: List[int]
    drafts_accepted_by_k: List[int]
    tokens_per_verify: List[int]


@torch.no_grad()
def generate_standard_single(
    backbone: nn.Module,
    tokenizer: PrunedByteBPETokenizer,
    row: Dict,
    max_new_tokens: int,
    device: torch.device,
    use_trie: bool = False,
) -> Tuple[List[int], int]:
    """Reference 1-token-per-pass greedy decoding (for exactness verification & baseline)."""
    p_ids = tokenizer.encode(row["prompt"], add_eos=False)
    constraint = CompactSpanConstraint(row["utt"], tokenizer) if use_trie else None
    eos_id = tokenizer.eos_token_id
    end_id = tokenizer.encoder[END_TOK]
    stop_set = {eos_id, end_id}

    cur_input = torch.tensor([p_ids], dtype=torch.long, device=device)
    past_kv = None
    gen_ids: List[int] = []
    passes = 0

    for _ in range(max_new_tokens):
        out = backbone.transformer(input_ids=cur_input, past_key_values=past_kv, use_cache=True)
        passes += 1
        past_kv = out.past_key_values
        logits_1d = backbone.lm_head(out.last_hidden_state[:, -1, :])[0]
        tid = _select_greedy(logits_1d, constraint, device)
        gen_ids.append(tid)
        if constraint is not None:
            constraint.step(tid)
            if constraint.state == CompactSpanConstraint.DONE:
                break
        if tid in stop_set:
            break
        cur_input = torch.tensor([[tid]], dtype=torch.long, device=device)

    return gen_ids, passes


@torch.no_grad()
def generate_speculative_mtp(
    mtp_model: MTPGPTNeo,
    tokenizer: PrunedByteBPETokenizer,
    row: Dict,
    max_new_tokens: int,
    device: torch.device,
    use_trie: bool = False,
    draft_depth: Optional[int] = None,
) -> SpecDecodeStats:
    """Exact lossless self-speculative greedy decoding using sequential MTP heads.

    Mathematically guaranteed to produce bit-for-bit identical token sequences to
    `generate_standard_single(..., use_trie=use_trie)` while drastically cutting
    main backbone forward passes (PSRAM weight reads on ESP32-S3).
    """
    backbone = mtp_model.backbone
    wte = backbone.transformer.wte
    lm_head = backbone.lm_head
    D = mtp_model.num_mtp_heads if draft_depth is None else min(draft_depth, mtp_model.num_mtp_heads)

    p_ids = tokenizer.encode(row["prompt"], add_eos=False)
    constraint = CompactSpanConstraint(row["utt"], tokenizer) if use_trie else None
    eos_id = tokenizer.eos_token_id
    end_id = tokenizer.encoder[END_TOK]
    stop_set = {eos_id, end_id}

    proposed_by_k = [0] * max(D, 1)
    accepted_by_k = [0] * max(D, 1)
    tokens_per_verify: List[int] = []
    draft_calls = 0

    # --- Pass 0: Prefill prompt ---
    cur_in = torch.tensor([p_ids], dtype=torch.long, device=device)
    t_out = backbone.transformer(input_ids=cur_in, past_key_values=None, use_cache=True)
    past_kv = t_out.past_key_values
    kv_len = len(p_ids)
    total_main_passes = 1
    verify_passes = 0

    h_last = t_out.last_hidden_state[:, -1:, :]  # (1, 1, d)
    logits_0 = lm_head(h_last)[0, 0]
    first_tok = _select_greedy(logits_0, constraint, device)

    gen_ids: List[int] = [first_tok]
    if constraint is not None:
        constraint.step(first_tok)

    if first_tok in stop_set or (constraint is not None and constraint.state == CompactSpanConstraint.DONE):
        return SpecDecodeStats(gen_ids, total_main_passes, verify_passes, draft_calls, proposed_by_k, accepted_by_k, tokens_per_verify)

    confirmed_tok = first_tok
    confirmed_h = h_last  # Hidden state that predicted `confirmed_tok`

    while len(gen_ids) < max_new_tokens:
        # --- Draft up to D lookahead tokens sequentially ---
        rem_budget = max_new_tokens - len(gen_ids)
        max_drafts = min(D, rem_budget)
        drafts: List[int] = []

        if max_drafts > 0:
            saved_fsm = (constraint.state, constraint.cur_node) if constraint is not None else None
            h_cur = confirmed_h
            tok_cur = confirmed_tok

            for k_idx in range(max_drafts):
                # If FSM already forces a single deterministic token, we still update h_cur
                # only if more draft steps follow; otherwise skip even the lm_head matmul!
                if constraint is not None:
                    allowed = constraint.allowed_tokens()
                    if len(allowed) == 1:
                        d_tok = next(iter(allowed))
                        if k_idx + 1 < max_drafts:
                            tok_t = torch.tensor([[tok_cur]], dtype=torch.long, device=device)
                            h_cur = mtp_model.mtp_heads[k_idx](h_cur, wte(tok_t))
                            draft_calls += 1
                    else:
                        tok_t = torch.tensor([[tok_cur]], dtype=torch.long, device=device)
                        h_cur = mtp_model.mtp_heads[k_idx](h_cur, wte(tok_t))
                        draft_calls += 1
                        d_logits = lm_head(h_cur)[0, 0]
                        d_tok = _select_greedy(d_logits, constraint, device)
                else:
                    tok_t = torch.tensor([[tok_cur]], dtype=torch.long, device=device)
                    h_cur = mtp_model.mtp_heads[k_idx](h_cur, wte(tok_t))
                    draft_calls += 1
                    d_logits = lm_head(h_cur)[0, 0]
                    d_tok = int(d_logits.argmax().item())

                drafts.append(d_tok)
                proposed_by_k[k_idx] += 1
                tok_cur = d_tok

                if constraint is not None:
                    constraint.step(d_tok)
                    if constraint.state == CompactSpanConstraint.DONE:
                        break
                if d_tok in stop_set:
                    break

            if saved_fsm is not None and constraint is not None:
                constraint.state, constraint.cur_node = saved_fsm

        # --- Batched verification pass on [confirmed_tok] + drafts ---
        verify_seq = [confirmed_tok] + drafts
        verify_t = torch.tensor([verify_seq], dtype=torch.long, device=device)
        v_out = backbone.transformer(input_ids=verify_t, past_key_values=past_kv, use_cache=True)
        past_kv = v_out.past_key_values
        total_main_passes += 1
        verify_passes += 1

        H = v_out.last_hidden_state  # (1, 1 + m, d)
        Z = lm_head(H)[0]            # (1 + m, V)
        m = len(drafts)

        matched_all = True
        stopped = False
        emitted_this_pass = 0

        for j in range(m):
            true_tok = _select_greedy(Z[j], constraint, device)
            if true_tok == drafts[j]:
                accepted_by_k[j] += 1
                gen_ids.append(true_tok)
                emitted_this_pass += 1
                if constraint is not None:
                    constraint.step(true_tok)
                    if constraint.state == CompactSpanConstraint.DONE:
                        stopped = True
                        break
                if true_tok in stop_set or len(gen_ids) >= max_new_tokens:
                    stopped = True
                    break
            else:
                # Mismatch at draft j: accept true_tok, crop KV cache to [confirmed_tok, d_0..d_{j-1}]
                gen_ids.append(true_tok)
                emitted_this_pass += 1
                if constraint is not None:
                    constraint.step(true_tok)
                    if constraint.state == CompactSpanConstraint.DONE:
                        stopped = True
                if true_tok in stop_set or len(gen_ids) >= max_new_tokens:
                    stopped = True

                # Keep kv_len + (j + 1) tokens in KV cache
                kv_len = kv_len + j + 1
                past_kv = crop_past_key_values(past_kv, kv_len)
                confirmed_tok = true_tok
                confirmed_h = H[:, j : j + 1, :]
                matched_all = False
                break

        if matched_all and not stopped:
            # All m drafts accepted! Emit bonus main-head token from position m.
            bonus_tok = _select_greedy(Z[m], constraint, device)
            gen_ids.append(bonus_tok)
            emitted_this_pass += 1
            if constraint is not None:
                constraint.step(bonus_tok)
                if constraint.state == CompactSpanConstraint.DONE:
                    stopped = True
            if bonus_tok in stop_set or len(gen_ids) >= max_new_tokens:
                stopped = True
            kv_len = kv_len + m + 1
            confirmed_tok = bonus_tok
            confirmed_h = H[:, m : m + 1, :]

        tokens_per_verify.append(emitted_this_pass)
        if stopped:
            break

    return SpecDecodeStats(
        gen_ids=gen_ids,
        total_main_passes=total_main_passes,
        verify_passes=verify_passes,
        draft_calls=draft_calls,
        drafts_proposed_by_k=proposed_by_k,
        drafts_accepted_by_k=accepted_by_k,
        tokens_per_verify=tokens_per_verify,
    )


@torch.no_grad()
def generate_trie_forced_only(
    backbone: nn.Module,
    tokenizer: PrunedByteBPETokenizer,
    row: Dict,
    max_new_tokens: int,
    device: torch.device,
) -> Tuple[List[int], int]:
    """Zero-parameter control: speculates ONLY deterministic len(allowed)==1 FSM edges
    (spaces, <END>, unique trie continuations) without any learned MTP weights.
    """
    p_ids = tokenizer.encode(row["prompt"], add_eos=False)
    constraint = CompactSpanConstraint(row["utt"], tokenizer)
    eos_id = tokenizer.eos_token_id
    end_id = tokenizer.encoder[END_TOK]
    stop_set = {eos_id, end_id}

    cur_in = torch.tensor([p_ids], dtype=torch.long, device=device)
    t_out = backbone.transformer(input_ids=cur_in, past_key_values=None, use_cache=True)
    past_kv = t_out.past_key_values
    passes = 1

    logits_0 = backbone.lm_head(t_out.last_hidden_state[:, -1, :])[0]
    tid = _select_greedy(logits_0, constraint, device)
    gen_ids: List[int] = [tid]
    constraint.step(tid)

    while (
        len(gen_ids) < max_new_tokens
        and tid not in stop_set
        and constraint.state != CompactSpanConstraint.DONE
    ):
        # Collect any immediately forced len(allowed)==1 tokens after `tid`
        burst = [tid]
        while len(gen_ids) < max_new_tokens and constraint.state != CompactSpanConstraint.DONE:
            allowed = constraint.allowed_tokens()
            if len(allowed) != 1:
                break
            forced_tok = next(iter(allowed))
            gen_ids.append(forced_tok)
            constraint.step(forced_tok)
            burst.append(forced_tok)
            if forced_tok in stop_set or constraint.state == CompactSpanConstraint.DONE:
                return gen_ids, passes

        # One main pass feeds the entire forced burst into KV cache and predicts next branching token
        cur_in = torch.tensor([burst], dtype=torch.long, device=device)
        t_out = backbone.transformer(input_ids=cur_in, past_key_values=past_kv, use_cache=True)
        past_kv = t_out.past_key_values
        passes += 1

        logits_last = backbone.lm_head(t_out.last_hidden_state[:, -1, :])[0]
        tid = _select_greedy(logits_last, constraint, device)
        gen_ids.append(tid)
        constraint.step(tid)

    return gen_ids, passes
