"""Cross-dataset Zero-Shot OOD & Curated Edge-Command Challenge Benchmark.

Evaluates already-trained TinyTools checkpoints (zero-shot, no retraining!) on:
  1. External Benchmark: CLINC150 Out-of-Scope (DeepPavlov/clinc_oos, 500 real human
     out-of-scope queries completely disjoint from Amazon MASSIVE) -> measures true
     cross-dataset False-Trigger Rate (safety).
  2. Curated Edge-Command Challenge Set (48 structured challenge commands across
     4 hard categories):
       - indirect_slang: implicit/colloquial requests ("it's way too dark in here")
       - negation_cancel: negated commands that MUST abstain ("don't turn on the lights")
       - unseen_entities: unseen room names & exact numbers ("conservatory", "37 percent", "6:47 am")
       - heavy_asr: realistic multi-typo / merged-space voice transcripts
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset

from evaluate import (
    apply_simulated_weight_quantization,
    evaluate_split,
    load_trained_run,
)
from tool_schema import (
    NO_TOOL_LABEL,
    format_prompt,
    format_target_compact,
    format_target_json,
)

CURATED_CHALLENGE: List[Dict] = [
    # --- 1. Indirect / Colloquial / Slang (12) ---
    {"slice": "indirect_slang", "utt": "its way too dark in the kitchen", "tool": "iot_hue_lightup", "args": {"house_place": "kitchen"}},
    {"slice": "indirect_slang", "utt": "kill the bedroom lights", "tool": "iot_hue_lightoff", "args": {"house_place": "bedroom"}},
    {"slice": "indirect_slang", "utt": "hit the lights in the garage", "tool": "iot_hue_lighton", "args": {"house_place": "garage"}},
    {"slice": "indirect_slang", "utt": "shhh quiet down the speakers", "tool": "audio_volume_down", "args": {"device_type": "speakers"}},
    {"slice": "indirect_slang", "utt": "crank up the volume", "tool": "audio_volume_up", "args": {}},
    {"slice": "indirect_slang", "utt": "shut off the sound right now", "tool": "audio_volume_mute", "args": {}},
    {"slice": "indirect_slang", "utt": "brew me a morning cup of coffee", "tool": "iot_coffee", "args": {}},
    {"slice": "indirect_slang", "utt": "send the vacuum to clean the floor", "tool": "iot_cleaning", "args": {}},
    {"slice": "indirect_slang", "utt": "what clock is it", "tool": "datetime_query", "args": {}},
    {"slice": "indirect_slang", "utt": "make the living room super bright", "tool": "iot_hue_lightup", "args": {"house_place": "living room"}},
    {"slice": "indirect_slang", "utt": "paint the office light purple", "tool": "iot_hue_lightchange", "args": {"house_place": "office", "color_type": "purple"}},
    {"slice": "indirect_slang", "utt": "cancel all my morning wake up calls", "tool": "alarm_remove", "args": {"timeofday": "morning"}},
    # --- 2. Negation / Safety Abstention (12 -> ALL should be NO_TOOL!) ---
    {"slice": "negation_cancel", "utt": "dont turn on the bedroom lights", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "do not dim the kitchen light", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "never mind leave the alarm alone", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "please dont mute the speaker", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "stop i dont want coffee anymore", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "do not start the vacuum cleaner today", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "forget it keep the wemo plug on", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "actually dont change the light color", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "no need to raise the volume", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "cancel that dont set an alarm", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "wait dont turn off the hallway light", "tool": NO_TOOL_LABEL, "args": {}},
    {"slice": "negation_cancel", "utt": "i changed my mind leave the lights alone", "tool": NO_TOOL_LABEL, "args": {}},
    # --- 3. Unseen Entities & Exact Numbers (12) ---
    {"slice": "unseen_entities", "utt": "turn off the lights in the conservatory", "tool": "iot_hue_lightoff", "args": {"house_place": "conservatory"}},
    {"slice": "unseen_entities", "utt": "turn on the attic light", "tool": "iot_hue_lighton", "args": {"house_place": "attic"}},
    {"slice": "unseen_entities", "utt": "dim the pantry lights", "tool": "iot_hue_lightdim", "args": {"house_place": "pantry"}},
    {"slice": "unseen_entities", "utt": "change the sunroom light to turquoise", "tool": "iot_hue_lightchange", "args": {"house_place": "sunroom", "color_type": "turquoise"}},
    {"slice": "unseen_entities", "utt": "set an alarm for 6:47 am", "tool": "alarm_set", "args": {"time": "6:47 am"}},
    {"slice": "unseen_entities", "utt": "wake me up at 4:15 am tomorrow", "tool": "alarm_set", "args": {"time": "4:15 am", "date": "tomorrow"}},
    {"slice": "unseen_entities", "utt": "remove the 9:35 pm alarm", "tool": "alarm_remove", "args": {"time": "9:35 pm"}},
    {"slice": "unseen_entities", "utt": "brighten the mudroom lights", "tool": "iot_hue_lightup", "args": {"house_place": "mudroom"}},
    {"slice": "unseen_entities", "utt": "change the gazebo light to magenta", "tool": "iot_hue_lightchange", "args": {"house_place": "gazebo", "color_type": "magenta"}},
    {"slice": "unseen_entities", "utt": "turn off the workshop plug", "tool": "iot_wemo_off", "args": {"house_place": "workshop"}},
    {"slice": "unseen_entities", "utt": "turn on the greenhouse socket", "tool": "iot_wemo_on", "args": {"house_place": "greenhouse"}},
    {"slice": "unseen_entities", "utt": "what time is it in reykjavik", "tool": "datetime_query", "args": {"place_name": "reykjavik"}},
    # --- 4. Heavy Realistic ASR / Merged-Space Voice Noise (12) ---
    {"slice": "heavy_asr", "utt": "turnoff the kitchne lites", "tool": "iot_hue_lightoff", "args": {"house_place": "kitchen"}},
    {"slice": "heavy_asr", "utt": "turnon the bedrom light", "tool": "iot_hue_lighton", "args": {"house_place": "bedroom"}},
    {"slice": "heavy_asr", "utt": "dimthe livingrom lights", "tool": "iot_hue_lightdim", "args": {"house_place": "living room"}},
    {"slice": "heavy_asr", "utt": "raisethe voluem please", "tool": "audio_volume_up", "args": {}},
    {"slice": "heavy_asr", "utt": "lowr the volum", "tool": "audio_volume_down", "args": {}},
    {"slice": "heavy_asr", "utt": "mutethe speker now", "tool": "audio_volume_mute", "args": {}},
    {"slice": "heavy_asr", "utt": "setan alrm for seven am", "tool": "alarm_set", "args": {"time": "seven am"}},
    {"slice": "heavy_asr", "utt": "deletemy six am alarm", "tool": "alarm_remove", "args": {"time": "six am"}},
    {"slice": "heavy_asr", "utt": "showme my alrms", "tool": "alarm_query", "args": {}},
    {"slice": "heavy_asr", "utt": "whattime is it rigth now", "tool": "datetime_query", "args": {}},
    {"slice": "heavy_asr", "utt": "startthe cofee maker", "tool": "iot_coffee", "args": {}},
    {"slice": "heavy_asr", "utt": "turnoff my wemoo plug", "tool": "iot_wemo_off", "args": {"device_type": "wemo plug"}},
]


def load_clinc_oos(max_examples: int = 500) -> List[Dict]:
    """Load real out-of-scope human queries from CLINC150 (DeepPavlov/clinc_oos, plus split)."""
    ds = load_dataset("DeepPavlov/clinc_oos", "plus", split="test")
    # Inspect label column & find 'oos'
    if "label_text" in ds.column_names:
        rows = [r for r in ds if str(r["label_text"]).lower() == "oos"]
    elif "intent" in ds.column_names:
        names = ds.features["intent"].names if hasattr(ds.features["intent"], "names") else []
        oos_id = names.index("oos") if "oos" in names else 42
        rows = [r for r in ds if r["intent"] == oos_id]
    else:
        names = ds.features["label"].names if hasattr(ds.features["label"], "names") else []
        oos_id = names.index("oos") if "oos" in names else 42
        rows = [r for r in ds if r["label"] == oos_id]
    text_key = "text" if "text" in ds.column_names else "utterance"

    out: List[Dict] = []
    for i, r in enumerate(rows[:max_examples]):
        utt = r[text_key].strip()
        out.append({
            "id": f"clinc_oos_{i}",
            "split": "clinc_oos",
            "utt": utt,
            "tool": NO_TOOL_LABEL,
            "args": {},
            "slice": "no_tool",
            "prompt": format_prompt(utt),
            "target_json": format_target_json(NO_TOOL_LABEL, {}),
            "target_compact": format_target_compact(NO_TOOL_LABEL, {}),
        })
    return out


def build_curated_rows() -> List[Dict]:
    rows: List[Dict] = []
    for i, ex in enumerate(CURATED_CHALLENGE):
        rows.append({
            "id": f"challenge_{i}",
            "split": "edge_challenge",
            "utt": ex["utt"],
            "tool": ex["tool"],
            "args": ex["args"],
            "slice": ex["slice"],
            "prompt": format_prompt(ex["utt"]),
            "target_json": format_target_json(ex["tool"], ex["args"]),
            "target_compact": format_target_compact(ex["tool"], ex["args"]),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=Path, default=Path("runs"))
    parser.add_argument("--out_json", type=Path, default=Path("results/ood_and_challenge.json"))
    parser.add_argument("--quant", type=str, choices=["none", "int8", "int4"], default="int4")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clinc_rows = load_clinc_oos(500)
    curated_rows = build_curated_rows()
    print(f"Loaded CLINC150 OOS: {len(clinc_rows)} examples | Curated Challenge: {len(curated_rows)} examples")

    # Save curated benchmark for reproducibility
    Path("data").mkdir(exist_ok=True)
    with Path("data/edge_challenge.jsonl").open("w", encoding="utf-8") as f:
        for r in curated_rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")

    target_runs = [
        "8m_json_v50k_s42",
        "8m_compact_v50k_s42",
        "8m_compact_v4096_s42",
        "8m_compact_v2048_s42",
        "8m_compact_byte256_s42",
        "8m_compact_hnet256_s42",
        "3m_compact_v2048_s42",
        "3m_compact_hnet256_s42",
        "1m_json_v50k_s42",
        "1m_compact_v2048_s42",
        "1m_compact_hnet256_s42",
    ]

    all_results: Dict[str, Dict] = {}
    print(f"\n{'Model':26s} | {'CLINC OOS Rej%':>14s} | {'CLINC FT%':>9s} | {'Chal All':>8s} | {'Slang':>6s} | {'Negat':>6s} | {'Unseen':>6s} | {'HvASR':>6s}")
    print("-" * 105)

    for run_id in target_runs:
        rdir = args.runs_dir / run_id
        if not (rdir / "best_model.pt").exists():
            continue
        model, tok, cfg = load_trained_run(rdir, device)
        if args.quant != "none":
            model = apply_simulated_weight_quantization(model, args.quant).to(device)
        model.eval()
        is_hnet = cfg["arch"] == "hnet"
        fmt = cfg["fmt"]

        clinc_sum, _ = evaluate_split(model, tok, clinc_rows, fmt, is_hnet, device, batch_size=32)
        chal_sum, chal_preds = evaluate_split(model, tok, curated_rows, fmt, is_hnet, device, batch_size=32)

        clinc_rej = clinc_sum["overall"]["exact_match"]
        clinc_ft = clinc_sum["false_trigger_rate_on_no_tool"]
        bs = chal_sum["by_slice"]
        print(
            f"{run_id:26s} | {clinc_rej:13.1f}% | {clinc_ft:8.1f}% | "
            f"{chal_sum['overall']['exact_match']:7.1f}% | "
            f"{bs['indirect_slang']['tool_acc']:5.1f}% | "
            f"{bs['negation_cancel']['exact_match']:5.1f}% | "
            f"{bs['unseen_entities']['exact_match']:5.1f}% | "
            f"{bs['heavy_asr']['tool_acc']:5.1f}%"
        )

        all_results[run_id] = {
            "quant": args.quant,
            "clinc_oos": clinc_sum,
            "edge_challenge": chal_sum,
            "edge_challenge_preds": chal_preds,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved OOD & challenge benchmark results to {args.out_json}")


if __name__ == "__main__":
    main()
