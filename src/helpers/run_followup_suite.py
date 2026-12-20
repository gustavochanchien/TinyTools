"""Follow-up suite (RTX 4080):
  Part A: Counterfactual Negation (CAD) + ASR-Noise Augmentation SFT on our 3 ESP32 champions:
    - 8m_compact_v4096_robust (4.00 MB INT4)
    - 8m_compact_hnet256_robust (4.14 MB INT4)
    - 1m_compact_v2048_robust (0.34 MB INT4)
  Part B: External Small-Model Benchmarks for broad comparison:
    1. prajjwal1/bert-tiny (4.4M params, ~2.3 MB INT4) — task-specific discriminative intent classifier
    2. HuggingFaceTB/SmolLM2-135M (135M params, ~72 MB INT4) — modern edge LLM upper-bound SFT
    3. Qwen/Qwen2.5-0.5B-Instruct (494M params, ~262 MB INT4) — modern Chinese-lab small instruct LLM (5-shot)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BertForSequenceClassification,
)

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from eval_ood_benchmarks import build_curated_rows, load_clinc_oos
from evaluate import apply_simulated_weight_quantization, load_jsonl, load_trained_run, evaluate_split
from tool_schema import (
    DEVICE_INTENTS,
    NO_TOOL_LABEL,
    format_prompt,
    parse_prediction_json,
    score_prediction,
)
from vocab_prune import compute_model_memory_stats


def run_cmd(cmd: List[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Part B1: Task-specific discriminative classifier (prajjwal1/bert-tiny, 4.4M)
# ---------------------------------------------------------------------------
class ClsDataset(Dataset):
    def __init__(self, rows: List[Dict], tok, label2id: Dict[str, int], max_len: int = 64):
        self.rows = rows
        self.tok = tok
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        enc = self.tok(r["utt"], truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.label2id[r["tool"]], dtype=torch.long),
        }


@torch.no_grad()
def eval_bert_cls(model, tok, rows: List[Dict], id2label: Dict[int, str], device: torch.device) -> Dict:
    model.eval()
    correct_all, correct_slice, counts_slice = 0, {}, {}
    bs = 64
    for i in range(0, len(rows), bs):
        batch = rows[i : i + bs]
        enc = tok([r["utt"] for r in batch], truncation=True, max_length=64, padding=True, return_tensors="pt").to(device)
        preds = model(**enc).logits.argmax(dim=-1).cpu().tolist()
        for r, pid in zip(batch, preds):
            ok = 1 if id2label[pid] == r["tool"] else 0
            correct_all += ok
            sl = r["slice"]
            correct_slice[sl] = correct_slice.get(sl, 0) + ok
            counts_slice[sl] = counts_slice.get(sl, 0) + 1
    return {
        "tool_acc": round(100.0 * correct_all / max(len(rows), 1), 2),
        "by_slice_tool_acc": {sl: round(100.0 * correct_slice[sl] / counts_slice[sl], 2) for sl in sorted(counts_slice)},
    }


def run_bert_tiny_baseline(data_dir: Path, clinc_rows: List[Dict], chal_rows: List[Dict], device: torch.device) -> Dict:
    print("\n=== External Baseline 1: prajjwal1/bert-tiny (4.4M Discriminative Tool Classifier) ===")
    labels = list(DEVICE_INTENTS) + [NO_TOOL_LABEL]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for i, l in enumerate(labels)}

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")

    model_name = "prajjwal1/bert-tiny"
    # prajjwal1/bert-tiny uses standard uncased BERT WordPiece vocab (30,522) without tokenizer.json
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=len(labels)).to(device)
    mem = compute_model_memory_stats(model)

    loader = DataLoader(ClsDataset(train_rows, tok, label2id), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)

    best_val = -1.0
    best_state = None
    for ep in range(1, 16):
        model.train()
        for b in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                input_ids=b["input_ids"].to(device),
                attention_mask=b["attention_mask"].to(device),
                labels=b["labels"].to(device),
            )
            out.loss.backward()
            opt.step()
        val_acc = eval_bert_cls(model, tok, val_rows, id2label, device)["tool_acc"]
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    fp_clean = eval_bert_cls(model, tok, test_clean, id2label, device)
    fp_asr = eval_bert_cls(model, tok, test_asr, id2label, device)

    q4 = apply_simulated_weight_quantization(model, "int4").to(device)
    q4_clean = eval_bert_cls(q4, tok, test_clean, id2label, device)
    q4_asr = eval_bert_cls(q4, tok, test_asr, id2label, device)
    q4_clinc = eval_bert_cls(q4, tok, clinc_rows, id2label, device)
    q4_chal = eval_bert_cls(q4, tok, chal_rows, id2label, device)

    print(
        f"  [bert-tiny | {mem['int4_mb']} MB INT4] Clean Tool={q4_clean['tool_acc']}% | "
        f"ASR Tool={q4_asr['tool_acc']}% | CLINC Rej={q4_clinc['tool_acc']}% | "
        f"Chal={q4_chal['by_slice_tool_acc']}"
    )
    return {
        "model_name": model_name,
        "type": "discriminative_classifier_only",
        "memory": mem,
        "fp_clean": fp_clean,
        "fp_asr": fp_asr,
        "int4_clean": q4_clean,
        "int4_asr": q4_asr,
        "int4_clinc_oos": q4_clinc,
        "int4_edge_challenge": q4_chal,
    }


# ---------------------------------------------------------------------------
# Part B2: Modern Edge LLM SFT Upper Bound (HuggingFaceTB/SmolLM2-135M)
# ---------------------------------------------------------------------------
def run_smollm2_135m_sft(data_dir: Path, clinc_rows: List[Dict], chal_rows: List[Dict], device: torch.device) -> Dict:
    print("\n=== External Baseline 2: HuggingFaceTB/SmolLM2-135M (135M Edge LLM SFT Upper Bound) ===")
    model_name = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    mem = compute_model_memory_stats(model)

    train_rows = load_jsonl(data_dir / "train.jsonl")
    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")

    # Encode JSON SFT dataset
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
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    t0 = time.time()
    for ep in range(1, 6):
        model.train()
        tot = 0.0
        for b in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                input_ids=b["input_ids"].to(device),
                attention_mask=b["attention_mask"].to(device),
                labels=b["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(out.loss.item())
        print(f"  SmolLM2-135M Epoch {ep}/5 | loss={tot/len(loader):.4f} | {time.time()-t0:.1f}s")

    model.eval()
    q4 = apply_simulated_weight_quantization(model, "int4").to(device)
    q4.eval()

    @torch.no_grad()
    def eval_gen(m, rows: List[Dict]) -> Dict:
        tok.padding_side = "left"
        scores_all, by_sl = [], {}
        tok_lens = []
        for i in tqdm(range(0, len(rows), 32), desc="SmolLM2 eval", leave=False):
            chunk = rows[i : i + 32]
            enc = tok([r["prompt"] for r in chunk], padding=True, return_tensors="pt").to(device)
            plen = enc["input_ids"].shape[1]
            out_ids = m.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for r, seq in zip(chunk, out_ids):
                g = seq[plen:].tolist()
                if tok.eos_token_id in g:
                    g = g[: g.index(tok.eos_token_id)]
                tok_lens.append(len(g))
                txt = tok.decode(g, skip_special_tokens=True).strip()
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

    clean_res = eval_gen(q4, test_clean)
    asr_res = eval_gen(q4, test_asr)
    clinc_res = eval_gen(q4, clinc_rows[:250])
    chal_res = eval_gen(q4, chal_rows)

    print(
        f"  [SmolLM2-135M SFT INT4 | {mem['int4_mb']} MB] Clean EM={clean_res['overall']['exact_match']}% "
        f"Tool={clean_res['overall']['tool_acc']}% | ASR EM={asr_res['overall']['exact_match']}% | "
        f"CLINC Rej={clinc_res['overall']['exact_match']}%"
    )
    return {
        "model_name": model_name,
        "type": "edge_llm_sft_upper_bound",
        "memory": mem,
        "int4_clean": clean_res,
        "int4_asr": asr_res,
        "int4_clinc_oos": clinc_res,
        "int4_edge_challenge": chal_res,
    }


# ---------------------------------------------------------------------------
# Part B3: Modern Chinese-Lab Small Instruct LLM (Qwen/Qwen2.5-0.5B-Instruct, 5-shot)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_qwen_05b_fewshot(data_dir: Path, clinc_rows: List[Dict], chal_rows: List[Dict], device: torch.device) -> Dict:
    print("\n=== External Baseline 3: Qwen/Qwen2.5-0.5B-Instruct (494M General Instruct, 5-shot) ===")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    mem = compute_model_memory_stats(model)

    test_clean = load_jsonl(data_dir / "test_clean.jsonl")
    test_asr = load_jsonl(data_dir / "test_asr_typo.jsonl")

    tools_str = ", ".join(list(DEVICE_INTENTS) + [NO_TOOL_LABEL])
    sys_msg = (
        f"Convert the user command into a single-line JSON tool call with keys \"tool\" and \"args\". "
        f"Allowed tools: {tools_str}. Output ONLY valid JSON, nothing else.\n"
        f"Examples:\n"
        f"CMD: dim the bedroom lights to twenty percent\nOUT: {{\"tool\": \"iot_hue_lightdim\", \"args\": {{\"change_amount\": \"twenty percent\", \"house_place\": \"bedroom\"}}}}\n"
        f"CMD: wake me up at seven am\nOUT: {{\"tool\": \"alarm_set\", \"args\": {{\"time\": \"seven am\"}}}}\n"
        f"CMD: turn off the kitchen plug\nOUT: {{\"tool\": \"iot_wemo_off\", \"args\": {{\"house_place\": \"kitchen\"}}}}\n"
        f"CMD: mute the volume\nOUT: {{\"tool\": \"audio_volume_mute\", \"args\": {{}}}}\n"
        f"CMD: tell me a joke about cats\nOUT: {{\"tool\": \"NO_TOOL\", \"args\": {{}}}}\n"
    )

    def eval_rows(rows: List[Dict]) -> Dict:
        scores_all, by_sl, tok_lens = [], {}, []
        for i in tqdm(range(0, len(rows), 32), desc="Qwen-0.5B eval", leave=False):
            chunk = rows[i : i + 32]
            prompts = [sys_msg + r["prompt"] for r in chunk]
            enc = tok(prompts, padding=True, return_tensors="pt").to(device)
            plen = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for r, seq in zip(chunk, out_ids):
                g = seq[plen:].tolist()
                if tok.eos_token_id in g:
                    g = g[: g.index(tok.eos_token_id)]
                tok_lens.append(len(g))
                txt = tok.decode(g, skip_special_tokens=True).strip()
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

    clean_res = eval_rows(test_clean)
    asr_res = eval_rows(test_asr)
    clinc_res = eval_rows(clinc_rows[:250])
    chal_res = eval_rows(chal_rows)

    print(
        f"  [Qwen2.5-0.5B-Inst 5-shot | {mem['int4_mb']} MB INT4] Clean EM={clean_res['overall']['exact_match']}% "
        f"Tool={clean_res['overall']['tool_acc']}% Syn={clean_res['overall']['syntax_valid']}% | "
        f"ASR EM={asr_res['overall']['exact_match']}% | CLINC Rej={clinc_res['overall']['exact_match']}% | "
        f"Negat={chal_res['by_slice']['negation_cancel']['exact_match']}%"
    )
    return {
        "model_name": model_name,
        "type": "general_instruct_llm_5shot",
        "memory": mem,
        "bf16_clean": clean_res,
        "bf16_asr": asr_res,
        "bf16_clinc_oos": clinc_res,
        "bf16_edge_challenge": chal_res,
    }


def main() -> None:
    py = sys.executable
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data")
    runs_dir = Path("runs")
    res_dir = Path("results")

    clinc_rows = load_clinc_oos(500)
    chal_rows = build_curated_rows()

    # ------------------------------------------------------------------
    # PART A: Counterfactual Negation (CAD) + ASR Augmentation SFT
    # ------------------------------------------------------------------
    robust_exps = [
        ("8m_compact_v4096_robust", "roneneldan/TinyStories-8M", "compact", 4096, "gptneo", 20, "3e-4"),
        ("8m_compact_hnet256_robust", "roneneldan/TinyStories-8M", "compact", 256, "hnet", 28, "5e-4"),
        ("1m_compact_v2048_robust", "roneneldan/TinyStories-1M", "compact", 2048, "gptneo", 22, "5e-4"),
    ]
    robust_ood_path = res_dir / "robust_ood_and_challenge.json"
    if robust_ood_path.exists():
        print("Skipping Part A (already saved in results/robust_ood_and_challenge.json)")
    else:
        robust_ood: Dict[str, Dict] = {}
        for exp_id, model_name, fmt, vocab_size, arch, ep, lr in robust_exps:
            rdir = runs_dir / exp_id
            if not (rdir / "best_model.pt").exists():
                run_cmd([
                    py, "src/train_sft.py",
                    "--model_name", model_name,
                    "--data_dir", str(data_dir),
                    "--out_dir", str(rdir),
                    "--fmt", fmt,
                    "--vocab_size", str(vocab_size),
                    "--arch", arch,
                    "--epochs", str(ep),
                    "--batch_size", "32",
                    "--lr", lr,
                    "--seed", "42",
                    "--augment_robust",
                ])
            for q in ["none", "int4"]:
                out_j = res_dir / f"{exp_id}_q{q}.json"
                if not out_j.exists():
                    cmd = [
                        py, "src/evaluate.py",
                        "--run_dir", str(rdir),
                        "--data_dir", str(data_dir),
                        "--out_json", str(out_j),
                        "--quant", q,
                    ]
                    if q != "none":
                        cmd.append("--skip_bpb")
                    run_cmd(cmd)

            # Also evaluate on CLINC150 OOS + Curated Edge Challenge at INT4
            m, tok, cfg = load_trained_run(rdir, device)
            m = apply_simulated_weight_quantization(m, "int4").to(device)
            m.eval()
            c_sum, _ = evaluate_split(m, tok, clinc_rows, cfg["fmt"], cfg["arch"] == "hnet", device, 32)
            ch_sum, ch_preds = evaluate_split(m, tok, chal_rows, cfg["fmt"], cfg["arch"] == "hnet", device, 32)
            bs = ch_sum["by_slice"]
            print(
                f"[ROBUST INT4 {exp_id:26s}] CLINC Rej={c_sum['overall']['exact_match']:.1f}% | "
                f"Slang={bs['indirect_slang']['tool_acc']:.1f}% | "
                f"Negat={bs['negation_cancel']['exact_match']:.1f}% | "
                f"UnseenTool={bs['unseen_entities']['tool_acc']:.1f}% | "
                f"HvASR Tool={bs['heavy_asr']['tool_acc']:.1f}% EM={bs['heavy_asr']['exact_match']:.1f}%"
            )
            robust_ood[exp_id] = {
                "clinc_oos": c_sum,
                "edge_challenge": ch_sum,
                "edge_challenge_preds": ch_preds,
            }

        robust_ood_path.write_text(json.dumps(robust_ood, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # PART B: External Small-Model Benchmarks
    # ------------------------------------------------------------------
    ext_results = {}
    ext_results["bert_tiny"] = run_bert_tiny_baseline(data_dir, clinc_rows, chal_rows, device)
    ext_results["smollm2_135m_sft"] = run_smollm2_135m_sft(data_dir, clinc_rows, chal_rows, device)
    ext_results["qwen25_05b_5shot"] = run_qwen_05b_fewshot(data_dir, clinc_rows, chal_rows, device)
    (res_dir / "external_small_models.json").write_text(json.dumps(ext_results, indent=2), encoding="utf-8")
    print("\nALL FOLLOW-UP EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()
