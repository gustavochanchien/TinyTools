"""Pure-PyTorch 1-stage H-Net-style Dynamic Chunking wrapper around a pretrained
GPT-Neo (TinyStories) transformer backbone operating on raw 256 bytes + tool tokens.

Implements the core mechanisms of Hwang, Wang, & Gu (2025) "Dynamic Chunking for
End-to-End Hierarchical Sequence Modeling" without requiring Mamba CUDA kernels:
  - Causal lightweight Stage-0 byte encoder (depthwise causal Conv1d + 1-layer GRU)
  - Cosine-similarity boundary router p_t = 0.5 * (1 - cos(q_t, k_{t-1}))
  - Dynamic chunk selection -> pretrained GPT-Neo transformer layers as main network M
  - Causal EMA smoothing + Straight-Through Estimator (STE) dechunking
  - Causal lightweight Stage-0 byte decoder + tied LM head
  - Exact H-Net ratio load-balancing loss L_ratio targeting compression ratio N
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


class CausalByteStage(nn.Module):
    """Lightweight causal sequence encoder/decoder over raw bytes (pure PyTorch, tiny footprint)."""

    def __init__(self, d_model: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.norm1 = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=True
        )
        self.pw_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal depthwise conv block
        h = self.norm1(x).transpose(1, 2)  # (B, D, T)
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = F.silu(self.dw_conv(h)).transpose(1, 2)
        x = x + self.pw_proj(h)

        # Causal recurrent block
        g, _ = self.gru(self.norm2(x))
        x = x + self.out_proj(g)
        return x


class HNetAdaptedGPTNeo(nn.Module):
    """Wraps a pretrained GPT-Neo (TinyStories) transformer backbone inside a 1-stage
    H-Net dynamic chunking encoder/router/dechunker over a 256-byte (+ special tokens) vocab.
    """

    def __init__(
        self,
        pretrained_gptneo: AutoModelForCausalLM,
        target_compression: float = 3.0,
        ratio_loss_weight: float = 0.03,
        forced_boundary_ids: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.config = pretrained_gptneo.config
        self.d_model = int(self.config.hidden_size)
        self.vocab_size = int(self.config.vocab_size)
        self.target_compression = float(target_compression)
        self.ratio_loss_weight = float(ratio_loss_weight)
        self.forced_boundary_ids = set(forced_boundary_ids or [])

        # Pretrained components (vocab already pruned to 256 bytes + tool tokens)
        self.wte = pretrained_gptneo.transformer.wte
        self.wpe = pretrained_gptneo.transformer.wpe
        self.drop = pretrained_gptneo.transformer.drop
        self.blocks = pretrained_gptneo.transformer.h
        self.ln_f = pretrained_gptneo.transformer.ln_f
        self.lm_head = pretrained_gptneo.lm_head
        # Ensure tied weights between input byte embeddings and output head
        self.lm_head.weight = self.wte.weight

        # Stage-0 byte encoder & decoder
        self.byte_encoder = CausalByteStage(self.d_model, kernel_size=4)
        self.byte_decoder = CausalByteStage(self.d_model, kernel_size=4)

        # H-Net cosine boundary router
        self.router_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.router_k = nn.Linear(self.d_model, self.d_model, bias=False)
        # Residual bypass projection (initialized small so main network contributes immediately)
        self.residual_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.final_norm = nn.LayerNorm(self.d_model)

    def _run_main_backbone(
        self, chunk_embeds: torch.Tensor, chunk_mask: torch.Tensor
    ) -> torch.Tensor:
        """Run pretrained GPT-Neo transformer blocks over compressed chunks."""
        B, M, D = chunk_embeds.shape
        device = chunk_embeds.device
        pos_ids = torch.arange(M, device=device).unsqueeze(0).expand(B, M)
        pos_ids = pos_ids.clamp(max=self.wpe.num_embeddings - 1)
        hidden = self.drop(chunk_embeds + self.wpe(pos_ids))

        # Build additive 4D causal + padding attention mask for GPT-Neo blocks
        # Shape: (B, 1, M, M) where 0.0 = attend, -1e4 = mask
        causal = torch.tril(torch.ones((M, M), device=device, dtype=torch.bool))
        key_valid = chunk_mask.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, M)
        allow = causal.unsqueeze(0).unsqueeze(0) & key_valid
        # Guarantee each row attends to at least position 0 to prevent NaNs on padded rows
        allow[:, :, :, 0] = True
        attn_mask = torch.where(
            allow,
            torch.zeros((), device=device, dtype=hidden.dtype),
            torch.tensor(-1e4, device=device, dtype=hidden.dtype),
        )

        for block in self.blocks:
            outputs = block(hidden, attention_mask=attn_mask)
            hidden = outputs[0]
        hidden = self.ln_f(hidden)
        return hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_routing: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, T = input_ids.shape
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones((B, T), dtype=torch.long, device=device)

        # 1. Stage-0 byte encoding
        x_emb = self.wte(input_ids)
        x_hat = self.byte_encoder(x_emb)  # (B, T, D)

        # 2. H-Net cosine-similarity boundary router
        q = F.normalize(self.router_q(x_hat), dim=-1, eps=1e-6)
        k = F.normalize(self.router_k(x_hat), dim=-1, eps=1e-6)
        cos_sim = (q[:, 1:, :] * k[:, :-1, :]).sum(dim=-1)  # (B, T-1)
        p_rest = 0.5 * (1.0 - cos_sim)
        p_first = torch.ones((B, 1), device=device, dtype=p_rest.dtype)
        p = torch.cat([p_first, p_rest], dim=1).clamp(1e-4, 1.0 - 1e-4)  # (B, T)

        b = (p >= 0.5).to(p.dtype)
        b[:, 0] = 1.0

        # Optionally guarantee atomic tool/slot tokens always open a fresh chunk
        if self.forced_boundary_ids:
            forced = torch.zeros_like(b, dtype=torch.bool)
            for fid in self.forced_boundary_ids:
                forced |= input_ids == fid
            b = torch.where(forced, torch.ones_like(b), b)

        valid_f = attention_mask.to(p.dtype)
        b_valid = b * valid_f
        p_valid = p * valid_f

        # 3. H-Net ratio load-balancing loss (targeting compression ratio N)
        denom = valid_f.sum().clamp(min=1.0)
        F_frac = b_valid.sum().detach() / denom
        G_frac = p_valid.sum() / denom
        N = self.target_compression
        ratio_loss = (N / max(N - 1.0, 1e-6)) * (
            (N - 1.0) * F_frac * G_frac + (1.0 - F_frac) * (1.0 - G_frac)
        )

        # 4. Dynamic chunk selection (gather boundary positions per batch element)
        chunk_counts = b_valid.long().sum(dim=1).clamp(min=1)  # (B,)
        max_m = int(chunk_counts.max().item())

        chunk_embeds = x_hat.new_zeros((B, max_m, self.d_model))
        chunk_probs = p.new_ones((B, max_m))
        chunk_mask = torch.zeros((B, max_m), dtype=torch.long, device=device)

        # Map each byte t -> its causal chunk index m(t) in [0, max_m - 1]
        chunk_idx_per_byte = (b_valid.long().cumsum(dim=1) - 1).clamp(min=0, max=max_m - 1)

        for i in range(B):
            pos = torch.nonzero(b_valid[i] > 0.5, as_tuple=False).squeeze(-1)
            if pos.numel() == 0:
                pos = torch.zeros(1, dtype=torch.long, device=device)
            m_i = pos.numel()
            chunk_embeds[i, :m_i] = x_hat[i, pos]
            chunk_probs[i, :m_i] = p[i, pos]
            chunk_mask[i, :m_i] = 1

        # 5. Pretrained GPT-Neo transformer backbone on compressed chunks
        z_tilde = self._run_main_backbone(chunk_embeds, chunk_mask)  # (B, max_m, D)

        # 6. Causal EMA smoothing over chunk outputs (differentiable w.r.t. router probs)
        z_bar_list: List[torch.Tensor] = [z_tilde[:, 0, :]]
        for m in range(1, max_m):
            pm = chunk_probs[:, m].unsqueeze(-1)  # (B, 1)
            z_bar_m = pm * z_tilde[:, m, :] + (1.0 - pm) * z_bar_list[-1]
            z_bar_list.append(z_bar_m)
        z_bar = torch.stack(z_bar_list, dim=1)  # (B, max_m, D)

        # 7. Causal dechunking + Straight-Through Estimator (STE) scaling
        gather_idx = chunk_idx_per_byte.unsqueeze(-1).expand(B, T, self.d_model)
        u = torch.gather(z_bar, dim=1, index=gather_idx)  # (B, T, D)

        c = torch.where(b > 0.5, p, 1.0 - p)
        c_ste = c + (1.0 - c).detach()
        h = self.residual_proj(x_hat) + c_ste.unsqueeze(-1) * u

        # 8. Stage-0 byte decoder -> logits
        dec = self.final_norm(self.byte_decoder(h))
        logits = self.lm_head(dec)

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "ratio_loss": ratio_loss,
            "actual_compression": (1.0 / F_frac.clamp(min=1e-4)),
        }

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            out["ce_loss"] = ce_loss
            out["loss"] = ce_loss + self.ratio_loss_weight * ratio_loss

        if return_routing:
            out["boundary_probs"] = p
            out["boundaries"] = b_valid

        return out

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int,
        stop_token_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Simple batched-or-single greedy autoregressive decoding."""
        self.eval()
        stop_set = set(stop_token_ids or []) | {eos_token_id}
        cur = input_ids.clone()
        B = cur.shape[0]
        finished = torch.zeros(B, dtype=torch.bool, device=cur.device)

        for _ in range(max_new_tokens):
            logits = self.forward(cur)["logits"][:, -1, :]
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, eos_token_id), next_tok)
            cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=1)
            for sid in stop_set:
                finished |= next_tok == sid
            if finished.all():
                break
        return cur
