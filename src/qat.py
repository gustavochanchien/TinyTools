"""Quantization-Aware Training (QAT) & Quantization-Aware Distillation (QAD) for TinyTools.

Implements Straight-Through Estimator (STE) symmetric group-64 INT4 fake quantization
matching `evaluate.apply_simulated_weight_quantization(..., mode="int4", group_size=64)`
and our C99 ESP32-S3 Q4_0 kernel (`firmware/tinytools_esp32/tinytools_core.h`).

Design:
  - Uses a clean forward-pre-hook / context manager or weight-swap wrapper so tied
    `wte` / `lm_head` weights remain tied, zero extra parameters are added, and
    checkpoints load directly into vanilla `GPTNeoForCausalLM` or `MTPGPTNeo`.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_q4_0_ste(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Group-64 symmetric INT4 fake quantization with Straight-Through Estimator (STE).

    Forward value matches `quantize_q4_0` (range [-7, 7]); backward gradient is identity.
    """
    orig_shape = w.shape
    w_f = w.float()
    flat = w_f.reshape(-1)
    pad_len = (group_size - (flat.numel() % group_size)) % group_size
    if pad_len > 0:
        flat_p = F.pad(flat, (0, pad_len))
    else:
        flat_p = flat
    groups = flat_p.view(-1, group_size)
    with torch.no_grad():
        scale = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
        q = torch.clamp(torch.round(groups / scale), -7.0, 7.0)
        deq = (q * scale).reshape(-1)[: flat.numel()].view(orig_shape)
    # Straight-through estimator: value is `deq`, gradient flows straight to `w`
    return (w_f + (deq - w_f).detach()).to(w.dtype)


class Q4FakeQuantLinear(nn.Module):
    """Wraps an existing `nn.Linear` to apply STE Q4_0 fake quantization on every forward."""

    def __init__(self, orig: nn.Linear, group_size: int = 64) -> None:
        super().__init__()
        self.orig = orig
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_q4_0_ste(self.orig.weight, self.group_size)
        return F.linear(x, w_q, self.orig.bias)


class Q4FakeQuantEmbedding(nn.Module):
    """Wraps an existing `nn.Embedding` to apply STE Q4_0 fake quantization on every forward."""

    def __init__(self, orig: nn.Embedding, group_size: int = 64) -> None:
        super().__init__()
        self.orig = orig
        self.group_size = group_size

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_q4_0_ste(self.orig.weight, self.group_size)
        return F.embedding(
            input_ids,
            w_q,
            padding_idx=self.orig.padding_idx,
            max_norm=self.orig.max_norm,
            norm_type=self.orig.norm_type,
            scale_grad_by_freq=self.orig.scale_grad_by_freq,
            sparse=self.orig.sparse,
        )


def _iter_module_parents(root: nn.Module) -> List[Tuple[nn.Module, str, nn.Module]]:
    items: List[Tuple[nn.Module, str, nn.Module]] = []
    for parent in root.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, (nn.Linear, nn.Embedding)) and not isinstance(
                child, (Q4FakeQuantLinear, Q4FakeQuantEmbedding)
            ):
                items.append((parent, name, child))
    return items


def enable_q4_qat(model: nn.Module, group_size: int = 64) -> int:
    """In-place wrap all Linear and Embedding modules with STE Q4_0 fake quantization.

    Preserves tied weight pointers (e.g., `wte.weight` and `lm_head.weight` share the same
    underlying `nn.Parameter` inside `.orig.weight`).
    """
    n_wrapped = 0
    for parent, name, child in _iter_module_parents(model):
        if isinstance(child, nn.Linear):
            setattr(parent, name, Q4FakeQuantLinear(child, group_size=group_size))
            n_wrapped += 1
        elif isinstance(child, nn.Embedding):
            setattr(parent, name, Q4FakeQuantEmbedding(child, group_size=group_size))
            n_wrapped += 1
    return n_wrapped


def disable_q4_qat(model: nn.Module) -> int:
    """Unwrap all QAT wrappers back to standard `nn.Linear` / `nn.Embedding` for clean saving."""
    n_unwrapped = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, (Q4FakeQuantLinear, Q4FakeQuantEmbedding)):
                setattr(parent, name, child.orig)
                n_unwrapped += 1
    return n_unwrapped


def qad_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Masked forward KL(teacher || student) at temperature T for Quantization-Aware Distillation."""
    if not mask.any():
        return student_logits.new_zeros(())
    s_l = student_logits[mask].float() / temperature
    t_l = teacher_logits[mask].float() / temperature
    t_prob = F.softmax(t_l, dim=-1)
    s_logp = F.log_softmax(s_l, dim=-1)
    kl = F.kl_div(s_logp, t_prob, reduction="batchmean")
    return kl * (temperature * temperature)
