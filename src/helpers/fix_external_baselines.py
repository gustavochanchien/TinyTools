"""Fair, properly formatted evaluation of external edge LLM baselines:
  - HuggingFaceTB/SmolLM2-135M (135M SFT upper bound, evaluated in BF16 & INT4)
  - Qwen/Qwen2.5-0.5B-Instruct (494M Chinese-lab instruct model using proper chat template, 5-shot)
Merges cleanly into results/external_small_models.json alongside prajjwal1/bert-tiny.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import apply_simulated_weight_quantization, load_jsonl
from tool_schema import DEVICE_INTENTS, NO_TOOL_LABEL, parse_prediction_json, score_prediction
from vocab_prune import compute_model_memory_stats


def clean_json_fence(txt: str) -> str:
    txt = txt.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
        txt = re.sub(r"\n?```$", "", txt)
    # Grab first JSON object line if model added extra commentary
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("{"):
            return line
    return txt


@torch.no_grad()
def eval_smollm(model, tok, rows: List[Dict], device: torch.device, show_samples: bool = False) -> Dict:
    model.eval()
    tok.padding_side = "left"
    scores_all, by_sl, tok_lens = [], {}, []
    for i in tqdm(range(0, len(rows), 32), desc="SmolLM2 eval", leave=False):
        chunk = rows[i : i + 32]
        # Match training tokenization exactly: add_special_tokens=False!
        enc = tok([r["prompt"] for r in chunk], padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        plen = enc["input_ids"].shape[1]
        out_ids = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for idx, (r, seq) in enumerate(zip(chunk, out_ids)):
            g = seq[plen:].tolist()
            if tok.eos_token_id in g:
                g = g[: g.index(tok.eos_token_id)]
            tok_lens.append(len(g))
            txt = tok.decode(g, skip_special_tokens=True).strip()
            if show_samples and i == 0 and idx < 3:
                print(f"    [SmolLM2 sample] CMD={r['utt']!r} -> {txt!r}")
            parsed = parse_prediction_json(txt)
            sc = score_prediction(parsed, r["tool"], r["args"])
            scores_all.append(sc)
            by_sl.setdefault(r["slice"], []).append(sc)

    def agg(lst):
        return {k: round(100.0 * float(np.mean([x[k] for x in lst])), 2) for k in lst[0]}

    return {
        "overall": agg(scores_all),
        "by_slice": {s: agg(v) for s, v in sorted(by_sl.items())},
        "avg_output_tokens": round(float(np.mean(tok_lens)), 2),
    }


def run_smollm2_135m_sft(data_dir: Path, clinc_rows: List[Dict], chal_rows: List[Dict], device: torch.device) -> Dict:
    print("\n=== Fair Baseline 2: HuggingFaceTB/SmolLM2-135M (135M Edge LLM SFT Upper Bound) ===")
    model_name = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Train in FP32 with autocast bf16 (avoid bf16 AdamW weight-update underflow!)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    mem = compute_model_memory_stats(model)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")

    samples = []
    for r in train_rows:
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        t_ids = tok.encode(r["target_json"], add_special_tokens=False) + [tok.eos_token_id]
        samples.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))

    def collate(batch):
        mx = max(len(x[0]) for x in batch)
        B = len(batch)
        ii = torch.full((B, mx), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((B, mx), dtype=torch.long)
        lb = torch.full((B, mx), -100, dtype=torch.long)
        for idx, (ids, l) in enumerate(batch):
            L = len(ids)
            ii[idx, :L] = torch.tensor(ids)
            am[idx, :L] = 1
            lb[idx, :L] = torch.tensor(l)
        return {"input_ids": ii, "attention_mask": am, "labels": lb}

    loader = DataLoader(samples, batch_size=16, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

    t0 = time.time()
    for ep in range(1, 7):
        model.train()
        tot = 0.0
        for b in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(
                    input_ids=b["input_ids"].to(device),
                    attention_mask=b["attention_mask"].to(device),
                    labels=b["labels"].to(device),
                )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(out.loss.item())
        print(f"  SmolLM2-135M Epoch {ep}/6 | loss={tot/len(loader):.4f} | {time.time()-t0:.1f}s")

    fp_clean = eval_smollm(model, tok, test_clean, device, show_samples=True)
    fp_asr = eval_smollm(model, tok, test_asr, device)
    print(f"  [SmolLM2-135M FP32] Clean EM={fp_clean['overall']['exact_match']}% Tool={fp_clean['overall']['tool_acc']}% | ASR EM={fp_asr['overall']['exact_match']}%")

    q4 = apply_simulated_weight_quantization(model, "int4").to(device)
    q4_clean = eval_smollm(q4, tok, test_clean, device)
    q4_asr = eval_smollm(q4, tok, test_asr, device)
    q4_clinc = eval_smollm(q4, tok, clinc_rows[:250], device)
    q4_chal = eval_smollm(q4, tok, chal_rows, device)

    print(
        f"  [SmolLM2-135M INT4 | {mem['int4_mb']} MB] Clean EM={q4_clean['overall']['exact_match']}% "
        f"Tool={q4_clean['overall']['tool_acc']}% | ASR EM={q4_asr['overall']['exact_match']}% | "
        f"CLINC Rej={q4_clinc['overall']['exact_match']}% | "
        f"Negat={q4_chal['by_slice']['negation_cancel']['exact_match']}% | "
        f"UnseenEM={q4_chal['by_slice']['unseen_entities']['exact_match']}% | "
        f"HvASR={q4_chal['by_slice']['heavy_asr']['exact_match']}%"
    )
    return {
        "model_name": model_name,
        "type": "edge_llm_sft_upper_bound",
        "memory": mem,
        "fp_clean": fp_clean,
        "fp_asr": fp_asr,
        "int4_clean": q4_clean,
        "int4_asr": q4_asr,
        "int4_clinc_oos": q4_clinc,
        "int4_edge_challenge": q4_chal,
    }


@torch.no_grad()
def run_qwen_05b_chat_fewshot(data_dir: Path, clinc_rows: List[Dict], chal_rows: List[Dict], device: torch.device) -> Dict:
    print("\n=== Fair Baseline 3: Qwen/Qwen2.5-0.5B-Instruct (494M, Proper Chat Template 5-shot) ===")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
    model.eval()
    mem = compute_model_memory_stats(model)

    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")

    tools_str = ", ".join(list(DEVICE_INTENTS) + [NO_TOOL_LABEL])
    base_messages = [
        {
            "role": "system",
            "content": (
                f"You map a smart-device voice command to a single-line JSON object with keys \"tool\" and \"args\". "
                f"Choose \"tool\" strictly from: {tools_str}. Use \"NO_TOOL\" for any non-device or negated request. "
                f"Reply with ONLY the raw JSON object."
            ),
        },
        {"role": "user", "content": "dim the bedroom lights to twenty percent"},
        {"role": "assistant", "content": '{"tool": "iot_hue_lightdim", "args": {"change_amount": "twenty percent", "house_place": "bedroom"}}'},
        {"role": "user", "content": "wake me up at seven am"},
        {"role": "assistant", "content": '{"tool": "alarm_set", "args": {"time": "seven am"}}'},
        {"role": "user", "content": "turn off the kitchen plug"},
        {"role": "assistant", "content": '{"tool": "iot_wemo_off", "args": {"house_place": "kitchen"}}'},
        {"role": "user", "content": "mute the volume"},
        {"role": "assistant", "content": '{"tool": "audio_volume_mute", "args": {}}'},
        {"role": "user", "content": "tell me a joke about cats"},
        {"role": "assistant", "content": '{"tool": "NO_TOOL", "args": {}}'},
    ]

    def eval_rows(rows: List[Dict], show_samples: bool = False) -> Dict:
        scores_all, by_sl, tok_lens = [], {}, []
        for i in tqdm(range(0, len(rows), 32), desc="Qwen-0.5B chat eval", leave=False):
            chunk = rows[i : i + 32]
            prompts = [
                tok.apply_chat_template(
                    base_messages + [{"role": "user", "content": r["utt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in chunk
            ]
            enc = tok(prompts, padding=True, return_tensors="pt").to(device)
            plen = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for idx, (r, seq) in enumerate(zip(chunk, out_ids)):
                g = seq[plen:].tolist()
                if tok.eos_token_id in g:
                    g = g[: g.index(tok.eos_token_id)]
                tok_lens.append(len(g))
                raw_txt = tok.decode(g, skip_special_tokens=True).strip()
                txt = clean_json_fence(raw_txt)
                if show_samples and i == 0 and idx < 3:
                    print(f"    [Qwen-0.5B sample] CMD={r['utt']!r} -> {txt!r}")
                parsed = parse_prediction_json(txt)
                sc = score_prediction(parsed, r["tool"], r["args"])
                scores_all.append(sc)
                by_sl.setdefault(r["slice"], []).append(sc)

        def agg(lst):
            return {k: round(100.0 * float(np.mean([x[k] for x in lst])), 2) for k in lst[0]}

        return {
            "overall": agg(scores_all),
            "by_slice": {s: agg(v) for s, v in sorted(by_sl.items())},
            "avg_output_tokens": round(float(np.mean(tok_lens)), 2),
        }

    clean_res = eval_rows(test_clean, show_samples=True)
    asr_res = eval_rows(test_asr)
    clinc_res = eval_rows(clinc_rows[:250])
    chal_res = eval_rows(chal_rows)

    print(
        f"  [Qwen2.5-0.5B-Inst Chat 5-shot | {mem['int4_mb']} MB INT4] "
        f"Clean EM={clean_res['overall']['exact_match']}% Tool={clean_res['overall']['tool_acc']}% Syn={clean_res['overall']['syntax_valid']}% | "
        f"ASR EM={asr_res['overall']['exact_match']}% | CLINC Rej={clinc_res['overall']['exact_match']}% | "
        f"Negat={chal_res['by_slice']['negation_cancel']['exact_match']}% | "
        f"UnseenEM={chal_res['by_slice']['unseen_entities']['exact_match']}%"
    )
    return {
        "model_name": model_name,
        "type": "general_instruct_llm_5shot_chat",
        "memory": mem,
        "bf16_clean": clean_res,
        "bf16_asr": asr_res,
        "bf16_clinc_oos": clinc_res,
        "bf16_edge_challenge": chal_res,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data")
    res_path = Path("results/external_small_models.json")
    ext = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}

    clinc_rows = load_clinc_oos(500)
    chal_rows = build_curated_rows()

    ext["smollm2_135m_sft"] = run_smollm2_135m_sft(data_dir, clinc_rows, chal_rows, device)
    ext["qwen25_05b_5shot"] = run_qwen_05b_chat_fewshot(data_dir, clinc_rows, chal_rows, device)
    res_path.write_text(json.dumps(ext, indent=2), encoding="utf-8")
    print(f"\nUpdated {res_path} cleanly!")


if __name__ == "__main__":
    main()
