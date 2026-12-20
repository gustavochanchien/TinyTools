"""Controlled BPB-Preservation & Catastrophic-Forgetting Ablation for TinyTools (4.00 MB INT4).

Tests zero-RAM-overhead methods (all producing an IDENTICAL 4.000 MB INT4 GPT-Neo checkpoint
fitting easily on an ESP32-S3 with 8 MB PSRAM) grounded in CS388 course concepts:

  1. Balanced 4k Vocabulary Pruning (CS388 Lec 6.2.0 / Bostrom & Durrett 2020):
     50/50 normalized frequency mixture of MASSIVE train + TinyStories train (strictly leak-free)
     so general English morphology is preserved instead of shattered into bytes.
  2. Post-Pruning LM Healing (Continued Pretraining):
     Brief (~20s) TinyStories train continuation immediately after 50k -> 4k pruning (keeping
     semantic tool-token embeddings frozen) so the backbone re-calibrates to 4k subwords.
  3. Multi-Task General-Text Replay Mixing (CS388 Lec 8.1.0 Instruction Tuning):
     Explicitly weighted TinyStories replay loss alongside CMD:/OUT: tool SFT on every step.
  4. Reference-Model KL-Regularized SFT (CS388 Lec 8.1.1 RLHF KL Penalty):
     Forward KL(p_ref || p_theta) against the frozen healed base LM on replay + tool-prompt tokens.
  5. Merged Rank-16 LoRA (W' = W + (alpha/r) B A):
     Low-rank adaptation of transformer attention/MLP + trainable special-token rows, merged back
     into vanilla GPT-Neo weights prior to INT4 quantization (0 extra inference parameters).
  6. Lower-Layer Freezing + Discriminative Layerwise LR (CS388 Lec 6.0.1 / Peters et al. 2019):
     Freeze lower transformer layers (h.0..h.2) and decay LR toward lower layers to preserve
     pretrained general-English representations.
  7. Hero Combined Run (+CopyAug +SpanTrie):
     Best BPB-preservation recipe + open-vocab CopyAug + Prompt-Span Trie FSM at exact 4.00 MB INT4.

Leak-Free Guarantees:
  - All TinyStories text used for vocab balancing, healing, and replay comes STRICTLY from the
    `train` split and is asserted disjoint from `data/tinystories_val120.jsonl` (validation).
  - Checkpoint selection uses ONLY MASSIVE `data/val.jsonl` CE loss.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import (
    apply_simulated_weight_quantization,
    evaluate_split,
    evaluate_tinystories_bpb,
    load_jsonl,
    load_trained_run,
)
from helpers.run_constrained_copy_study import (
    evaluate_split_constrained,
    exact_mcnemar_p,
    unseen_seen_metrics,
)
from tool_schema import token_semantic_phrase
from train_sft import (
    ToolSFTDataset,
    build_copy_augmentation_rows,
    evaluate_loss,
    make_collate_fn,
    row_prompt_and_target,
    set_seed,
)
from vocab_prune import (
    PrunedByteBPETokenizer,
    _extract_gpt2_vocab_and_merges,
    adapt_gptneo_vocab,
    compute_model_memory_stats,
    gpt2_bytes_to_unicode,
    verify_tokenizer_roundtrip,
)

MODEL_NAME = "roneneldan/TinyStories-8M"
TARGET_BASE_VOCAB = 4096
SEED = 42


# ---------------------------------------------------------------------------
# 1. Strictly Leak-Free TinyStories Train Streamer & Packed LM Dataset
# ---------------------------------------------------------------------------

def load_tinystories_train_corpus(
    val_cache_path: Path = Path("data/tinystories_val120.jsonl"),
    train_cache_path: Path = Path("data/tinystories_train_4000.jsonl"),
    num_train_stories: int = 4000,
) -> Tuple[List[str], List[str]]:
    """Load strictly leak-free TinyStories train stories, asserted disjoint from val120."""
    # Ensure val120 exists so we can assert zero overlap
    if not val_cache_path.exists():
        val_stream = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        val_stories = []
        for row in val_stream:
            txt = row["text"].strip()
            if txt:
                val_stories.append(txt)
            if len(val_stories) >= 120:
                break
        val_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with val_cache_path.open("w", encoding="utf-8") as f:
            for txt in val_stories:
                f.write(json.dumps({"text": txt}, ensure_ascii=True) + "\n")
    else:
        val_stories = [
            json.loads(line)["text"].strip()
            for line in val_cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    val_set = set(val_stories)

    if train_cache_path.exists():
        train_stories = [
            json.loads(line)["text"].strip()
            for line in train_cache_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        print(f"Streaming {num_train_stories} TinyStories TRAIN stories (strictly leak-free)...", flush=True)
        stream = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        train_stories = []
        seen = set()
        for row in stream:
            txt = row["text"].strip()
            if len(txt) < 120 or txt in val_set or txt in seen:
                continue
            seen.add(txt)
            train_stories.append(txt)
            if len(train_stories) >= num_train_stories:
                break
        train_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with train_cache_path.open("w", encoding="utf-8") as f:
            for txt in train_stories:
                f.write(json.dumps({"text": txt}, ensure_ascii=True) + "\n")

    overlap = len(set(train_stories) & val_set)
    assert overlap == 0, f"Leakage detected: {overlap} stories overlap with validation!"
    return train_stories[:3800], train_stories[3800:4000]


class PackedLMDataset(Dataset):
    """Packs TinyStories texts into fixed-length contiguous token blocks for fast healing/replay."""

    def __init__(self, texts: Sequence[str], tokenizer: PrunedByteBPETokenizer, seq_len: int = 256) -> None:
        all_ids: List[int] = []
        for txt in texts:
            all_ids.extend(tokenizer.encode(txt, add_eos=True))
        n_blocks = len(all_ids) // seq_len
        self.blocks: List[List[int]] = [
            all_ids[i * seq_len : (i + 1) * seq_len] for i in range(n_blocks)
        ]

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.blocks[idx], dtype=torch.long)


# ---------------------------------------------------------------------------
# 2. Balanced Merge-Closed Byte-Safe Vocabulary Pruning (Lec 6.2.0 / Bostrom & Durrett)
# ---------------------------------------------------------------------------

def build_balanced_pruned_tokenizer_and_mapping(
    base_model_name: str,
    massive_texts: Sequence[str],
    general_texts: Sequence[str],
    target_base_vocab: int = 4096,
    massive_weight: float = 0.50,
    special_tokens: Sequence[str] = (),
) -> Tuple[PrunedByteBPETokenizer, Dict[int, int], Dict[str, List[int]]]:
    """Build a 4k byte-safe merge-closed BPE vocab from a normalized mixture of
    MASSIVE train frequencies and general-English (TinyStories train) frequencies.
    """
    base_encoder, base_bpe_ranks, eos_token, base_tok = _extract_gpt2_vocab_and_merges(base_model_name)
    base_decoder: Dict[int, str] = {v: k for k, v in base_encoder.items()}
    byte_encoder: Dict[int, str] = gpt2_bytes_to_unicode()
    byte_decoder: Dict[str, int] = {v: k for k, v in byte_encoder.items()}

    mandatory: Set[str] = set(byte_encoder.values()) | {eos_token}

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

    c_massive: Counter = Counter()
    for txt in massive_texts:
        for tid in base_tok.encode(txt):
            tok_str = base_decoder[tid]
            if tok_str not in mandatory:
                c_massive[tok_str] += 1

    c_general: Counter = Counter()
    for txt in general_texts:
        for tid in base_tok.encode(txt):
            tok_str = base_decoder[tid]
            if tok_str not in mandatory:
                c_general[tok_str] += 1

    tot_m = float(max(sum(c_massive.values()), 1))
    tot_g = float(max(sum(c_general.values()), 1))

    all_cands = set(c_massive.keys()) | set(c_general.keys())
    scored: List[Tuple[float, str]] = []
    for tok_str in all_cands:
        sc = massive_weight * (c_massive[tok_str] / tot_m) + (1.0 - massive_weight) * (c_general[tok_str] / tot_g)
        scored.append((sc, tok_str))
    scored.sort(key=lambda x: (-x[0], base_encoder[x[1]]))

    kept_tokens: Set[str] = set(mandatory)
    for _sc, tok_str in scored:
        add_set = closure(tok_str) - kept_tokens
        if len(kept_tokens) + len(add_set) <= target_base_vocab:
            kept_tokens.update(add_set)
        if len(kept_tokens) >= target_base_vocab:
            break

    if len(kept_tokens) < target_base_vocab:
        for (a, b), _rank in sorted(base_bpe_ranks.items(), key=lambda x: x[1]):
            merged = a + b
            if merged in kept_tokens:
                continue
            if a in kept_tokens and b in kept_tokens:
                kept_tokens.add(merged)
            if len(kept_tokens) >= target_base_vocab:
                break

    kept_merges = {
        (a, b): r
        for (a, b), r in base_bpe_ranks.items()
        if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens
    }

    kept_sorted = sorted(kept_tokens, key=lambda t: base_encoder[t])
    new_encoder: Dict[str, int] = {}
    old_to_new_id: Dict[int, int] = {}
    for new_id, tok_str in enumerate(kept_sorted):
        new_encoder[tok_str] = new_id
        old_to_new_id[base_encoder[tok_str]] = new_id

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

    tok = PrunedByteBPETokenizer(
        encoder=new_encoder,
        bpe_ranks=kept_merges,
        byte_encoder=byte_encoder,
        byte_decoder=byte_decoder,
        eos_token=eos_token,
        special_tokens=clean_specials,
    )
    return tok, old_to_new_id, special_init_old_ids


def compute_token_fertility(tok: PrunedByteBPETokenizer, texts: Sequence[str]) -> Dict[str, float]:
    """Measure tokens/byte and average tokens/string to quantify subword fragmentation."""
    tot_toks = 0
    tot_bytes = 0
    for t in texts:
        b = len(t.encode("utf-8"))
        if b == 0:
            continue
        tot_toks += len(tok.encode(t, add_eos=False))
        tot_bytes += b
    return {
        "tokens_per_byte": round(tot_toks / max(tot_bytes, 1), 4),
        "bytes_per_token": round(tot_bytes / max(tot_toks, 1), 3),
    }


# ---------------------------------------------------------------------------
# 3. Post-Pruning LM Healing (Continued Pretraining on TinyStories train)
# ---------------------------------------------------------------------------

def heal_pruned_model(
    model: AutoModelForCausalLM,
    tokenizer: PrunedByteBPETokenizer,
    train_stories: Sequence[str],
    dev_stories: Sequence[str],
    base_vocab_size: int,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 64,
    seq_len: int = 256,
    lr: float = 4e-4,
) -> Tuple[AutoModelForCausalLM, Dict[str, float]]:
    """Briefly continue LM pretraining on TinyStories train after 50k -> 4k pruning.
    Freezes the newly added special tool-token rows so their semantic phrase init stays intact.
    """
    set_seed(SEED)
    train_ds = PackedLMDataset(train_stories, tokenizer, seq_len=seq_len)
    dev_ds = PackedLMDataset(dev_stories, tokenizer, seq_len=seq_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False)

    # Mask gradients on special-token rows (> base_vocab_size) during healing
    grad_mask = torch.ones((tokenizer.vocab_size, 1), device=device)
    grad_mask[base_vocab_size:] = 0.0
    hook = model.transformer.wte.weight.register_hook(lambda g: g * grad_mask.to(g.dtype))

    # Weight decay only on non-embedding / non-norm params so special-token rows don't decay!
    decay_params, no_decay_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "wte" in n or "wpe" in n or "ln" in n:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.01}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=lr,
    )
    total_steps = max(len(train_loader) * epochs, 1)
    warmup = max(int(0.08 * total_steps), 1)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    @torch.no_grad()
    def eval_dev_ce() -> float:
        model.eval()
        tot_loss, tot_b = 0.0, 0
        for blk in dev_loader:
            blk = blk.to(device)
            out = model(input_ids=blk, labels=blk)
            tot_loss += float(out.loss.item()) * blk.shape[0]
            tot_b += blk.shape[0]
        return tot_loss / max(tot_b, 1)

    t0 = time.time()
    pre_dev_ce = eval_dev_ce()
    print(f"  [Heal] Packed {len(train_ds)} train blocks ({len(train_ds)*seq_len:,} toks) | pre_dev_ce={pre_dev_ce:.4f}", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_steps = 0.0, 0
        for blk in train_loader:
            blk = blk.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(input_ids=blk, labels=blk).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            n_steps += 1
        dev_ce = eval_dev_ce()
        print(f"  [Heal] Epoch {ep}/{epochs} | train_ce={ep_loss/max(n_steps,1):.4f} | dev_ce={dev_ce:.4f} | {time.time()-t0:.1f}s", flush=True)

    hook.remove()
    model.eval()
    return model, {
        "pre_dev_ce": round(pre_dev_ce, 4),
        "post_dev_ce": round(dev_ce, 4),
        "train_blocks": len(train_ds),
        "heal_time_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 4. Self-Contained Mergeable LoRA (Zero Inference Overhead: W' = W + (a/r)BA)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Drop-in rank-r LoRA adapter around nn.Linear that merges cleanly back to nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling
        return out + delta

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        merged_delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(merged_delta.to(self.base.weight.dtype))
        self.base.weight.requires_grad_(True)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(True)
        return self.base


def apply_lora_to_gptneo(model: AutoModelForCausalLM, r: int = 16, alpha: float = 32.0) -> Tuple[int, int]:
    """Wrap all attention & MLP linear layers in transformer.h with mergeable LoRA."""
    for p in model.parameters():
        p.requires_grad_(False)

    target_names = {"q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj"}
    n_wrapped = 0
    for block in model.transformer.h:
        for parent in (block.attn.attention, block.mlp):
            for name in list(vars(parent)["_modules"].keys()):
                if name in target_names:
                    child = getattr(parent, name)
                    if isinstance(child, nn.Linear):
                        setattr(parent, name, LoRALinear(child, r=r, alpha=alpha))
                        n_wrapped += 1
    assert n_wrapped == len(model.transformer.h) * 6, f"Expected {len(model.transformer.h)*6} LoRA layers, got {n_wrapped}"

    # Also allow final LayerNorm and special-token embedding rows to adapt
    for p in model.transformer.ln_f.parameters():
        p.requires_grad_(True)
    model.transformer.wte.weight.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def merge_and_unwrap_lora(model: AutoModelForCausalLM) -> AutoModelForCausalLM:
    """Merge all LoRALinear adapters back into standard nn.Linear (0 extra inference params)."""
    for block in model.transformer.h:
        for parent in (block.attn.attention, block.mlp):
            for name in list(vars(parent)["_modules"].keys()):
                child = getattr(parent, name)
                if isinstance(child, LoRALinear):
                    setattr(parent, name, child.merge_to_linear())
    for p in model.parameters():
        p.requires_grad_(True)
    model.tie_weights()
    return model


# ---------------------------------------------------------------------------
# 5. Unified SFT Trainer with Replay, KL Anchor, LoRA, and Lower-Layer Freezing
# ---------------------------------------------------------------------------

def train_bpb_sft_variant(
    run_id: str,
    init_state_dict: Dict[str, torch.Tensor],
    tokenizer: PrunedByteBPETokenizer,
    base_vocab_size: int,
    base_train_rows: List[Dict],
    val_rows: List[Dict],
    ts_train_stories: Sequence[str],
    out_dir: Path,
    device: torch.device,
    ref_model: Optional[AutoModelForCausalLM] = None,
    epochs: int = 12,
    lr: float = 3e-4,
    batch_size: int = 32,
    replay_weight: float = 0.0,
    kl_weight: float = 0.0,
    use_lora: bool = False,
    lora_r: int = 16,
    freeze_bottom_layers: int = 0,
    use_llrd: bool = False,
    augment_copy: bool = False,
) -> Tuple[AutoModelForCausalLM, Dict]:
    set_seed(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out_dir / "tokenizer.json")

    # Construct fresh GPT-Neo at pruned vocab size and load exact starting weights
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    d_model = model.transformer.wte.weight.shape[1]
    model.transformer.wte = nn.Embedding(tokenizer.vocab_size, d_model)
    model.lm_head = nn.Linear(d_model, tokenizer.vocab_size, bias=False)
    model.config.vocab_size = tokenizer.vocab_size
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.tie_weights()
    model.load_state_dict(init_state_dict)
    model.to(device)

    train_rows = list(base_train_rows)
    if augment_copy:
        copy_aug = build_copy_augmentation_rows(base_train_rows, seed=SEED)
        train_rows = train_rows + copy_aug
        random.Random(SEED + 2026).shuffle(train_rows)

    train_ds = ToolSFTDataset(train_rows, tokenizer, "compact", max_len=384)
    val_ds = ToolSFTDataset(val_rows, tokenizer, "compact", max_len=384)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    replay_loader = None
    if replay_weight > 0.0 or kl_weight > 0.0:
        replay_ds = PackedLMDataset(ts_train_stories, tokenizer, seq_len=128)
        replay_loader = DataLoader(replay_ds, batch_size=16, shuffle=True, drop_last=True)

    hooks = []
    if use_lora:
        trainable_n, total_n = apply_lora_to_gptneo(model, r=lora_r, alpha=float(lora_r * 2))
        # Freeze the 4,096 base English embedding rows; train ONLY the 50 new tool-token rows!
        # Use weight_decay=0.0 on wte/ln_f so AdamW decoupled decay never perturbs frozen rows.
        sp_mask = torch.zeros((tokenizer.vocab_size, 1), device=device)
        sp_mask[base_vocab_size:] = 1.0
        hooks.append(model.transformer.wte.weight.register_hook(lambda g: g * sp_mask.to(g.dtype)))
        lora_decay, lora_nodecay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "wte" in n or "ln_f" in n or p.ndim < 2:
                lora_nodecay.append(p)
            else:
                lora_decay.append(p)
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_decay, "weight_decay": 0.01},
                {"params": lora_nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
        )
        print(f"  [{run_id}] LoRA r={lora_r} enabled (base vocab rows bit-frozen, 50 special rows + adapters trainable)", flush=True)
    elif freeze_bottom_layers > 0 or use_llrd:
        # Peters et al. (2019) + CS388 Lec 6.0.1: freeze bottom layers & decay LR toward bottom
        for p in model.transformer.wpe.parameters():
            p.requires_grad_(False)
        for li in range(freeze_bottom_layers):
            for p in model.transformer.h[li].parameters():
                p.requires_grad_(False)

        n_layers = len(model.transformer.h)
        param_groups = []
        # Embeddings: gentle LR on base tokens via smaller LR; special tokens still move smoothly
        param_groups.append({"params": [model.transformer.wte.weight], "lr": lr * 0.45, "weight_decay": 0.0})
        for li in range(freeze_bottom_layers, n_layers):
            depth_from_top = (n_layers - 1) - li
            layer_lr = lr * (0.78 ** depth_from_top) if use_llrd else lr
            param_groups.append({"params": list(model.transformer.h[li].parameters()), "lr": layer_lr, "weight_decay": 0.01})
        param_groups.append({"params": list(model.transformer.ln_f.parameters()), "lr": lr, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(param_groups)
        print(
            f"  [{run_id}] Peters/Lec6.0.1 freezing h.0..h.{freeze_bottom_layers-1} + LLRD={use_llrd}",
            flush=True,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = max(int(total_steps * 0.08), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val_ce = float("inf")
    best_state = None
    history: List[Dict] = []
    t0 = time.time()

    replay_iter = iter(replay_loader) if replay_loader is not None else None

    for epoch in range(1, epochs + 1):
        model.train()
        ep_tool_ce = 0.0
        ep_rep_ce = 0.0
        ep_kl = 0.0
        ep_steps = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out_tool = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss_tool = out_tool.loss
                loss = loss_tool

                loss_rep_val = 0.0
                loss_kl_val = 0.0

                if replay_loader is not None:
                    try:
                        rep_ids = next(replay_iter)
                    except StopIteration:
                        replay_iter = iter(replay_loader)
                        rep_ids = next(replay_iter)
                    rep_ids = rep_ids.to(device)
                    out_rep = model(input_ids=rep_ids, labels=rep_ids)

                    if replay_weight > 0.0:
                        loss = loss + replay_weight * out_rep.loss
                        loss_rep_val = float(out_rep.loss.item())

                    if kl_weight > 0.0 and ref_model is not None:
                        # Forward KL(p_ref || p_theta) on replay text (mode-covering anchor!)
                        with torch.no_grad():
                            ref_logits = ref_model(input_ids=rep_ids).logits[:, :-1, :].float()
                            ref_probs = F.softmax(ref_logits, dim=-1)
                            ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                        cur_log_probs = F.log_softmax(out_rep.logits[:, :-1, :].float(), dim=-1)
                        kl_rep = (ref_probs * (ref_log_probs - cur_log_probs)).sum(dim=-1).mean()

                        # Also anchor tool-prompt prefix tokens (labels == -100, mask == 1)
                        # so OOD English queries keep base LM representations!
                        prompt_mask = (labels[:, 1:] == -100) & (attention_mask[:, 1:] == 1)
                        if prompt_mask.any():
                            with torch.no_grad():
                                ref_p_logits = ref_model(
                                    input_ids=input_ids, attention_mask=attention_mask
                                ).logits[:, :-1, :].float()
                                ref_p_probs = F.softmax(ref_p_logits, dim=-1)
                                ref_p_lp = F.log_softmax(ref_p_logits, dim=-1)
                            cur_p_lp = F.log_softmax(out_tool.logits[:, :-1, :].float(), dim=-1)
                            kl_tok = (ref_p_probs * (ref_p_lp - cur_p_lp)).sum(dim=-1)
                            kl_prompt = kl_tok[prompt_mask].mean()
                            kl_loss = 0.7 * kl_rep + 0.3 * kl_prompt
                        else:
                            kl_loss = kl_rep

                        loss = loss + kl_weight * kl_loss
                        loss_kl_val = float(kl_loss.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_tool_ce += float(loss_tool.item())
            ep_rep_ce += loss_rep_val
            ep_kl += loss_kl_val
            ep_steps += 1

        val_metrics = evaluate_loss(model, val_loader, device, is_hnet=False)
        val_ce = val_metrics["val_ce"]
        improved = val_ce < best_val_ce
        if improved:
            best_val_ce = val_ce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        rec = {
            "epoch": epoch,
            "tool_ce": round(ep_tool_ce / max(ep_steps, 1), 4),
            "rep_ce": round(ep_rep_ce / max(ep_steps, 1), 4),
            "kl": round(ep_kl / max(ep_steps, 1), 4),
            "val_ce": round(val_ce, 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        if epoch in (1, epochs // 2, epochs) or improved:
            mark = " *" if improved else ""
            print(
                f"  [{run_id}] Ep {epoch:2d}/{epochs} | tool={rec['tool_ce']:.4f} | "
                f"rep={rec['rep_ce']:.3f} | kl={rec['kl']:.3f} | val={rec['val_ce']:.4f}{mark}",
                flush=True,
            )

    for h in hooks:
        h.remove()

    # Load best validation checkpoint; merge LoRA cleanly into standard GPT-Neo weights
    assert best_state is not None
    model.load_state_dict(best_state)
    if use_lora:
        model = merge_and_unwrap_lora(model)
    model.to(device)
    model.eval()

    mem_stats = compute_model_memory_stats(model)
    torch.save(model.state_dict(), out_dir / "best_model.pt")
    cfg = {
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "fmt": "compact",
        "vocab_size_requested": TARGET_BASE_VOCAB,
        "vocab_size_actual": tokenizer.vocab_size,
        "arch": "gptneo",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": SEED,
        "replay_weight": replay_weight,
        "kl_weight": kl_weight,
        "use_lora": use_lora,
        "lora_r": lora_r if use_lora else 0,
        "freeze_bottom_layers": freeze_bottom_layers,
        "use_llrd": use_llrd,
        "augment_copy": augment_copy,
        "best_val_ce": round(best_val_ce, 5),
        "train_time_s": round(time.time() - t0, 1),
        "adapted_memory": mem_stats,
    }
    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return model, cfg


# ---------------------------------------------------------------------------
# 6. Qualitative Nucleus-Sampling Generation Check (CS388 Lec 5.1.1)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_nucleus_story(
    model: AutoModelForCausalLM,
    tokenizer: PrunedByteBPETokenizer,
    prompt: str,
    device: torch.device,
    max_new: int = 45,
    top_p: float = 0.9,
    temperature: float = 0.8,
    seed: int = 123,
) -> str:
    """Generate a short English continuation via top-p (nucleus) sampling to qualitatively
    illustrate general-language fluency vs catastrophic forgetting at INT4.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    ids = tokenizer.encode(prompt, add_eos=False)
    cur = torch.tensor([ids], dtype=torch.long, device=device)
    out_ids: List[int] = []
    # Mask special tool tokens during pure-text continuation check
    sp_ids = list(tokenizer.special_token_ids)

    for _ in range(max_new):
        logits = model(input_ids=cur).logits[0, -1, :].float() / max(temperature, 1e-5)
        if sp_ids:
            logits[sp_ids] = -1e9
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        keep = cdf <= top_p
        keep[0] = True
        filtered_probs = sorted_probs * keep.float()
        filtered_probs = filtered_probs / filtered_probs.sum().clamp(min=1e-9)
        pick = torch.multinomial(filtered_probs, num_samples=1, generator=gen)
        tid = int(sorted_idx[pick].item())
        if tid == tokenizer.eos_token_id:
            break
        out_ids.append(tid)
        cur = torch.cat([cur, torch.tensor([[tid]], dtype=torch.long, device=device)], dim=1)

    return prompt + tokenizer.decode(out_ids, skip_eos=True)


# ---------------------------------------------------------------------------
# 7. Full Evaluation Harness (FP32 BPB, INT4 BPB, INT4 Clean/Unseen/ASR/CLINC +SpanTrie)
# ---------------------------------------------------------------------------

def evaluate_full_variant(
    label: str,
    model_fp32: AutoModelForCausalLM,
    tokenizer: PrunedByteBPETokenizer,
    test_clean: List[Dict],
    test_asr: List[Dict],
    clinc_rows: List[Dict],
    curated_rows: List[Dict],
    unseen_ids: Set[str],
    seen_slot_ids: Set[str],
    device: torch.device,
    eval_trie: bool = True,
) -> Tuple[Dict, Dict[str, float], Dict[str, float], Dict[str, float]]:
    model_fp32.eval()
    mem = compute_model_memory_stats(model_fp32)
    bpb_fp32 = evaluate_tinystories_bpb(model_fp32, tokenizer, is_hnet=False, device=device)

    q_model = apply_simulated_weight_quantization(model_fp32, "int4").to(device)
    q_model.eval()
    bpb_int4 = evaluate_tinystories_bpb(q_model, tokenizer, is_hnet=False, device=device)

    # Unconstrained INT4
    cln_u, cln_u_preds = evaluate_split(q_model, tokenizer, test_clean, "compact", False, device, batch_size=32)
    asr_u, _ = evaluate_split(q_model, tokenizer, test_asr, "compact", False, device, batch_size=32)
    clinc_u, clinc_u_preds = evaluate_split(q_model, tokenizer, clinc_rows, "compact", False, device, batch_size=32)
    chal_u, chal_u_preds = evaluate_split(q_model, tokenizer, curated_rows, "compact", False, device, batch_size=32)
    ss_u = unseen_seen_metrics(cln_u_preds, unseen_ids, seen_slot_ids)

    res: Dict = {
        "label": label,
        "memory": mem,
        "bpb_fp32": bpb_fp32,
        "bpb_int4": bpb_int4,
        "int4_unconstrained": {
            "clean_em": cln_u["overall"]["exact_match"],
            "tool_acc": cln_u["overall"]["tool_acc"],
            "syntax_valid": cln_u["overall"]["syntax_valid"],
            "seen_slot_em": ss_u["seen_slot_em"],
            "m_unseen_72": ss_u["unseen_em"],
            "c_unseen_12": chal_u["by_slice"]["unseen_entities"]["exact_match"],
            "negation_12": chal_u["by_slice"]["negation_cancel"]["exact_match"],
            "asr_em": asr_u["overall"]["exact_match"],
            "clinc_oos": clinc_u["overall"]["exact_match"],
            "clean_ft": cln_u["false_trigger_rate_on_no_tool"],
        },
    }

    clean_map = {p["id"]: float(p["exact_match"]) for p in cln_u_preds}
    chal_map = {p["id"]: float(p["exact_match"]) for p in chal_u_preds if p["slice"] == "unseen_entities"}
    clinc_map = {p["id"]: float(p["exact_match"]) for p in clinc_u_preds}

    if eval_trie:
        cln_t, cln_t_preds = evaluate_split_constrained(q_model, tokenizer, test_clean, False, device, batch_size=32)
        asr_t, _ = evaluate_split_constrained(q_model, tokenizer, test_asr, False, device, batch_size=32)
        clinc_t, clinc_t_preds = evaluate_split_constrained(q_model, tokenizer, clinc_rows, False, device, batch_size=32)
        chal_t, chal_t_preds = evaluate_split_constrained(q_model, tokenizer, curated_rows, False, device, batch_size=32)
        ss_t = unseen_seen_metrics(cln_t_preds, unseen_ids, seen_slot_ids)
        res["int4_spantrie"] = {
            "clean_em": cln_t["overall"]["exact_match"],
            "tool_acc": cln_t["overall"]["tool_acc"],
            "syntax_valid": cln_t["overall"]["syntax_valid"],
            "seen_slot_em": ss_t["seen_slot_em"],
            "m_unseen_72": ss_t["unseen_em"],
            "c_unseen_12": chal_t["by_slice"]["unseen_entities"]["exact_match"],
            "negation_12": chal_t["by_slice"]["negation_cancel"]["exact_match"],
            "asr_em": asr_t["overall"]["exact_match"],
            "clinc_oos": clinc_t["overall"]["exact_match"],
            "clean_ft": cln_t["false_trigger_rate_on_no_tool"],
        }
        # Save trie maps under separate key in return if needed
        res["_trie_maps"] = {
            "clean": {p["id"]: float(p["exact_match"]) for p in cln_t_preds},
            "chal": {p["id"]: float(p["exact_match"]) for p in chal_t_preds if p["slice"] == "unseen_entities"},
            "clinc": {p["id"]: float(p["exact_match"]) for p in clinc_t_preds},
        }

    # Qualitative English samples at INT4
    prompts = [
        "Once upon a time, a little robot named Tim wanted to",
        "Lily looked outside the window and saw a big",
        "Tom was very happy because his friend gave him a",
    ]
    res["int4_story_samples"] = [
        sample_nucleus_story(q_model, tokenizer, p, device, max_new=36, seed=100 + i)
        for i, p in enumerate(prompts)
    ]

    return res, clean_map, chal_map, clinc_map


def main() -> None:
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TinyTools BPB-Preservation & CS388 Course-Method Study (device={device}) ===", flush=True)

    data_dir = Path("data")
    study_dir = Path("runs/bpb_study")
    study_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)

    # Load all datasets
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")
    meta = json.loads((data_dir / "schema_meta.json").read_text(encoding="utf-8"))
    special_tokens = list(meta["special_tokens"])

    clinc_rows = load_clinc_oos(500)
    curated_rows = build_curated_rows()

    seen_vals = {v.lower() for r in train_rows for v in r["args"].values()}
    unseen_ids = {r["id"] for r in test_clean if any(v.lower() not in seen_vals for v in r["args"].values())}
    seen_slot_ids = {r["id"] for r in test_clean if r["args"] and r["id"] not in unseen_ids}

    ts_train_stories, ts_dev_stories = load_tinystories_train_corpus()
    print(f"Loaded TinyStories train={len(ts_train_stories)}, dev={len(ts_dev_stories)} (0 overlap with val120)", flush=True)

    # -----------------------------------------------------------------------
    # Phase A: Diagnostic BPB Floor (Pruning vs Unbalanced Vocab vs Healing)
    # -----------------------------------------------------------------------
    print("\n--- Phase A: Building Balanced 4k Tokenizer & Measuring Pre-SFT BPB Floors ---", flush=True)
    massive_texts = [p + t for p, t in (row_prompt_and_target(r, "compact") for r in train_rows)]
    bal_tok, bal_old2new, bal_sp_init = build_balanced_pruned_tokenizer_and_mapping(
        base_model_name=MODEL_NAME,
        massive_texts=massive_texts,
        general_texts=ts_train_stories,
        target_base_vocab=TARGET_BASE_VOCAB,
        massive_weight=0.50,
        special_tokens=special_tokens,
    )
    verify_tokenizer_roundtrip(bal_tok, massive_texts[:300] + list(ts_dev_stories[:100]))
    bal_tok.save(study_dir / "balanced_v4096_tokenizer.json")
    base_vocab_size = bal_tok.vocab_size - len(bal_tok.special_tokens)

    # Compare fertility against existing MASSIVE-only 4k tokenizer
    m4k_model, m4k_tok, _ = load_trained_run(Path("runs/8m_compact_v4096_s42"), device)
    test_utts = [r["utt"] for r in test_clean]
    fertility = {
        "massive_4k_on_tinystories_dev": compute_token_fertility(m4k_tok, ts_dev_stories),
        "balanced_4k_on_tinystories_dev": compute_token_fertility(bal_tok, ts_dev_stories),
        "massive_4k_on_massive_test": compute_token_fertility(m4k_tok, test_utts),
        "balanced_4k_on_massive_test": compute_token_fertility(bal_tok, test_utts),
    }
    print("  Token Fertility (tokens/byte — lower = less fragmentation):", json.dumps(fertility, indent=2), flush=True)

    # Measure pre-SFT BPB floors (unhealed MASSIVE-4k vs unhealed Balanced-4k vs healed Balanced-4k)
    raw_base_50k = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    raw_bal_4k = adapt_gptneo_vocab(copy.deepcopy(raw_base_50k), bal_tok, bal_old2new, bal_sp_init).to(device)
    unhealed_bal_state = {k: v.detach().cpu().clone() for k, v in raw_bal_4k.state_dict().items()}

    # Build unhealed MASSIVE-only 4k for exact diagnostic floor
    from vocab_prune import build_pruned_tokenizer_and_mapping
    _, m_old2new, m_sp_init = build_pruned_tokenizer_and_mapping(
        MODEL_NAME, massive_texts, TARGET_BASE_VOCAB, special_tokens
    )
    raw_m4k = adapt_gptneo_vocab(copy.deepcopy(raw_base_50k), m4k_tok, m_old2new, m_sp_init).to(device)
    del raw_base_50k

    floor_m4k_unhealed = evaluate_tinystories_bpb(raw_m4k, m4k_tok, False, device)
    floor_bal_unhealed = evaluate_tinystories_bpb(raw_bal_4k, bal_tok, False, device)
    del raw_m4k

    print(
        f"  [Pre-SFT Floors] MASSIVE-4k unhealed BPB={floor_m4k_unhealed['tinystories_bpb']:.4f} | "
        f"Balanced-4k unhealed BPB={floor_bal_unhealed['tinystories_bpb']:.4f}",
        flush=True,
    )

    # Heal Balanced-4k once and cache
    healed_path = study_dir / "base_4k_bal_healed.pt"
    if healed_path.exists():
        healed_bal_4k = copy.deepcopy(raw_bal_4k).to(device)
        healed_bal_4k.load_state_dict(torch.load(healed_path, map_location="cpu", weights_only=True))
        healed_bal_4k.eval()
        heal_stats = {"cached": True}
    else:
        healed_bal_4k, heal_stats = heal_pruned_model(
            model=copy.deepcopy(raw_bal_4k).to(device),
            tokenizer=bal_tok,
            train_stories=ts_train_stories,
            dev_stories=ts_dev_stories,
            base_vocab_size=base_vocab_size,
            device=device,
            epochs=3,
            batch_size=64,
            seq_len=256,
            lr=4e-4,
        )
        torch.save(healed_bal_4k.state_dict(), healed_path)

    healed_bal_state = {k: v.detach().cpu().clone() for k, v in healed_bal_4k.state_dict().items()}
    floor_bal_healed_fp32 = evaluate_tinystories_bpb(healed_bal_4k, bal_tok, False, device)
    healed_q4 = apply_simulated_weight_quantization(healed_bal_4k, "int4").to(device)
    floor_bal_healed_int4 = evaluate_tinystories_bpb(healed_q4, bal_tok, False, device)
    del healed_q4, raw_bal_4k

    print(
        f"  [Pre-SFT Healed Floor] Balanced-4k healed FP32 BPB={floor_bal_healed_fp32['tinystories_bpb']:.4f} | "
        f"INT4 BPB={floor_bal_healed_int4['tinystories_bpb']:.4f}",
        flush=True,
    )

    # Frozen reference model for Lecture 8.1.1 KL regularization
    ref_model = copy.deepcopy(healed_bal_4k).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    del healed_bal_4k

    # -----------------------------------------------------------------------
    # Phase B: Train Controlled Ablation Variants (All Exact 4.000 MB INT4!)
    # -----------------------------------------------------------------------
    print("\n--- Phase B: Training Controlled 4.00 MB INT4 BPB-Preservation Variants ---", flush=True)
    trained_models: Dict[str, Tuple[AutoModelForCausalLM, PrunedByteBPETokenizer, Dict]] = {}

    # R0: Existing MASSIVE-4k baseline (for exact apples-to-apples comparison)
    trained_models["R0_baseline_massive4k"] = (m4k_model, m4k_tok, {"source": "runs/8m_compact_v4096_s42"})

    # Also include existing CopyAug baseline for exact comparison with R7!
    m4k_ca_model, m4k_ca_tok, _ = load_trained_run(Path("runs/8m_compact_v4096_copyaug_s42"), device)
    trained_models["R0b_baseline_massive4k_copyaug"] = (m4k_ca_model, m4k_ca_tok, {"source": "runs/8m_compact_v4096_copyaug_s42"})

    specs = [
        # (run_id, init_state, epochs, lr, replay_w, kl_w, use_lora, freeze_k, use_llrd, aug_copy)
        ("R1_balvocab", unhealed_bal_state, 12, 3e-4, 0.0, 0.0, False, 0, False, False),
        ("R2_balvocab_heal", healed_bal_state, 12, 3e-4, 0.0, 0.0, False, 0, False, False),
        ("R3_bal_heal_replay", healed_bal_state, 12, 3e-4, 0.30, 0.0, False, 0, False, False),
        ("R4_bal_heal_replay_kl", healed_bal_state, 12, 3e-4, 0.25, 0.20, False, 0, False, False),
        ("R5_bal_heal_replay_lora", healed_bal_state, 14, 1e-3, 0.25, 0.15, True, 0, False, False),
        ("R6_bal_heal_replay_freeze_llrd", healed_bal_state, 14, 3e-4, 0.25, 0.20, False, 3, True, False),
        ("R7_hero_bal_heal_rep_kl_copyaug", healed_bal_state, 20, 3e-4, 0.25, 0.20, False, 0, False, True),
        ("R8_hero_lora_rep_kl_copyaug", healed_bal_state, 20, 1e-3, 0.25, 0.15, True, 0, False, True),
    ]

    for (run_id, init_sd, epochs, lr, rep_w, kl_w, use_lora, freeze_k, use_llrd, aug_copy) in specs:
        run_out = study_dir / run_id
        if (run_out / "best_model.pt").exists():
            print(f"  [Cache Hit] Loading {run_id} from {run_out}", flush=True)
            mdl, tk, cfg = load_trained_run(run_out, device)
        else:
            mdl, cfg = train_bpb_sft_variant(
                run_id=run_id,
                init_state_dict=init_sd,
                tokenizer=bal_tok,
                base_vocab_size=base_vocab_size,
                base_train_rows=train_rows,
                val_rows=val_rows,
                ts_train_stories=ts_train_stories,
                out_dir=run_out,
                device=device,
                ref_model=ref_model if kl_w > 0 else None,
                epochs=epochs,
                lr=lr,
                batch_size=32,
                replay_weight=rep_w,
                kl_weight=kl_w,
                use_lora=use_lora,
                lora_r=16,
                freeze_bottom_layers=freeze_k,
                use_llrd=use_llrd,
                augment_copy=aug_copy,
            )
            tk = bal_tok
        trained_models[run_id] = (mdl.cpu(), tk, cfg)

    del ref_model
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Phase C: Unified Full Evaluation (FP32 BPB + INT4 BPB + INT4 Tool + SpanTrie)
    # -----------------------------------------------------------------------
    print("\n--- Phase C: Evaluating All Variants at FP32 & INT4 (4.000 MB) ---", flush=True)
    header = (
        f"{'Variant (All 4.00 MB INT4)':34s} | {'INT4MB':>6s} | {'BPB32':>5s} | {'BPB4':>5s} | "
        f"{'ClnU':>5s} | {'ClnT':>5s} | {'MUnT':>5s} | {'CUnT':>5s} | {'ASRT':>5s} | {'CLINU':>5s} | {'CLINT':>5s}"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    eval_results: Dict[str, Dict] = {}
    u_clean_maps: Dict[str, Dict[str, float]] = {}
    u_clinc_maps: Dict[str, Dict[str, float]] = {}
    t_clean_maps: Dict[str, Dict[str, float]] = {}
    t_clinc_maps: Dict[str, Dict[str, float]] = {}

    for run_id, (mdl_cpu, tk, cfg) in trained_models.items():
        mdl = mdl_cpu.to(device)
        res, cm, _chm, clm = evaluate_full_variant(
            label=run_id,
            model_fp32=mdl,
            tokenizer=tk,
            test_clean=test_clean,
            test_asr=test_asr,
            clinc_rows=clinc_rows,
            curated_rows=curated_rows,
            unseen_ids=unseen_ids,
            seen_slot_ids=seen_slot_ids,
            device=device,
            eval_trie=True,
        )
        mdl.cpu()
        torch.cuda.empty_cache()

        u_clean_maps[run_id] = cm
        u_clinc_maps[run_id] = clm
        t_maps = res.pop("_trie_maps")
        t_clean_maps[run_id] = t_maps["clean"]
        t_clinc_maps[run_id] = t_maps["clinc"]
        res["train_config"] = cfg
        eval_results[run_id] = res

        u = res["int4_unconstrained"]
        t = res["int4_spantrie"]
        print(
            f"{run_id:34s} | {res['memory']['int4_mb']:6.3f} | "
            f"{res['bpb_fp32']['tinystories_bpb']:5.2f} | {res['bpb_int4']['tinystories_bpb']:5.2f} | "
            f"{u['clean_em']:5.1f} | {t['clean_em']:5.1f} | {t['m_unseen_72']:5.1f} | "
            f"{t['c_unseen_12']:5.1f} | {t['asr_em']:5.1f} | {u['clinc_oos']:5.1f} | {t['clinc_oos']:5.1f}",
            flush=True,
        )

    # Paired McNemar Tests
    print("\n--- Exact Paired McNemar Tests (INT4 +SpanTrie) ---", flush=True)
    mcnemar_pairs = [
        ("R4_bal_heal_replay_kl", "R0_baseline_massive4k", "R4 (Bal+Heal+Rep+KL) vs R0 Baseline"),
        ("R5_bal_heal_replay_lora", "R0_baseline_massive4k", "R5 (LoRA+Rep+KL) vs R0 Baseline"),
        ("R6_bal_heal_replay_freeze_llrd", "R0_baseline_massive4k", "R6 (Freeze+LLRD+Rep+KL) vs R0 Baseline"),
        ("R7_hero_bal_heal_rep_kl_copyaug", "R0b_baseline_massive4k_copyaug", "R7 (Hero+CopyAug) vs R0b CopyAug"),
        ("R8_hero_lora_rep_kl_copyaug", "R0b_baseline_massive4k_copyaug", "R8 (LoRA+CopyAug) vs R0b CopyAug"),
    ]
    mcnemar_out: Dict[str, Dict] = {}
    for a, b, desc in mcnemar_pairs:
        row_m = {}
        for sname, m_dict in [("clean_582", t_clean_maps), ("clinc_oos_500", t_clinc_maps)]:
            ids = set(m_dict[a].keys())
            ao = sum(1 for k in ids if m_dict[a][k] == 1.0 and m_dict[b][k] == 0.0)
            bo = sum(1 for k in ids if m_dict[a][k] == 0.0 and m_dict[b][k] == 1.0)
            row_m[sname] = {"a_only": ao, "b_only": bo, "p": exact_mcnemar_p(ao, bo)}
        mcnemar_out[desc] = row_m
        print(
            f"  {desc:40s} | Clean p={row_m['clean_582']['p']:.2e} ({row_m['clean_582']['a_only']}/{row_m['clean_582']['b_only']}) | "
            f"CLINC p={row_m['clinc_oos_500']['p']:.2e} ({row_m['clinc_oos_500']['a_only']}/{row_m['clinc_oos_500']['b_only']})",
            flush=True,
        )

    # Print qualitative story continuations (R0 vs R4 vs R7)
    print("\n--- Qualitative General-English Fluency Samples (INT4, 4.00 MB, top-p=0.9) ---", flush=True)
    for key in ("R0_baseline_massive4k", "R4_bal_heal_replay_kl", "R5_bal_heal_replay_lora", "R7_hero_bal_heal_rep_kl_copyaug"):
        print(f"\n[{key} | INT4 BPB={eval_results[key]['bpb_int4']['tinystories_bpb']:.2f}]:")
        for s in eval_results[key]["int4_story_samples"]:
            print("  >", s.replace("\n", " "))

    payload = {
        "diagnostics": {
            "fertility": fertility,
            "pre_sft_floors": {
                "massive_4k_unhealed_fp32": floor_m4k_unhealed,
                "balanced_4k_unhealed_fp32": floor_bal_unhealed,
                "balanced_4k_healed_fp32": floor_bal_healed_fp32,
                "balanced_4k_healed_int4": floor_bal_healed_int4,
            },
            "heal_stats": heal_stats,
        },
        "runs": eval_results,
        "mcnemar": mcnemar_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json = res_dir / "bpb_preservation_study.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full BPB-preservation study to {out_json} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
