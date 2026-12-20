# TinyTools

**Specializing Sub-10 MB Language Models for Embedded Tool-Calling on Microcontrollers**

[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.17187.69926-00CCBB.svg)](https://doi.org/10.13140/RG.2.2.17187.69926)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--0963--7520-A6CE39.svg)](https://orcid.org/0009-0005-0963-7520)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/tinytools.pdf)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Target: ESP32-S3](https://img.shields.io/badge/Hardware-XIAO_ESP32--S3-00979D.svg)](firmware/tinytools_esp32/)

**TinyTools** is a family of **0.36–4.40 MB 4-bit (`Q4_0`)** tool-calling language models adapted from ultra-small pretrained backbones (`TinyStories` 1M, 3M, and 8M) that execute natively on an $8–$10 **Seeed Studio XIAO ESP32-S3 Sense** (512 KB SRAM, 8 MB OPI PSRAM, 8 MB Flash) while preserving fluent general English, out-of-scope rejection, and negation safety.

> *Origin:* Originally developed as a final project for **CS388: Natural Language Processing** with **Prof. Jessy Li** at The University of Texas at Austin (Fall 2026), and subsequently extended and cleaned with 3-seed validation, continuous-relaxation QAD (`RelaxQAT`), real Whisper ASR benchmarks, and live XIAO ESP32-S3 C99 silicon measurements.

Rather than inventing a black-box objective, TinyTools systematically composes established SFT, compression, and decoding methods at microcontroller scale — including **vocabulary pruning** (mBERT / VocabTrim), **RLHF-style replay + reference-model forward-KL regularization** (InstructGPT, benchmarked against LoRA and ULMFiT layer freezing), **finite-state constrained decoding** (Outlines-style `SpanTrie`), **counterfactually augmented data (CAD)**, **H-Net dynamic byte chunking**, **DeepSeek-V3 sequential Multi-Token Prediction (`MTP-3`)**, and **deployment-aligned continuous-relaxation QAD (`RelaxQAT` / `QATFactory`)**.

<p align="center">
  <img src="paper/figures/tinytools_pipeline.png" alt="TinyTools Pipeline Overview" width="95%">
</p>

---

## Key Highlights

- **Sub-5 MB Embedded Tool Calling:** Compact atomic tool tokens + balanced byte-safe vocabulary pruning shrink `TinyStories-8M` from `19.7M / 11.75 MB` to `7.90M / 5.06 MB` (`8.69M / 5.46 MB` with 3 MTP lookahead heads), and `1M` to `0.66M / 0.62 MB` (`0.64 MB` with MTP-3).
- **Zero-RAM Forgetting Preservation:** Post-pruning healing + general-text replay + forward-KL regularization hold held-out `TinyStories` INT4 BPB at **0.70** (vs. **4.99** naive SFT) and lift CLINC150 out-of-scope rejection from **81.2% → 88.8%** ($p = 2 \times 10^{-5}$) with **0 extra inference bytes**.
- **Clean-First + Masked-KL `RelaxQAT` Hero (`TinyTools-8M`):** Continuous $8\text{b}\to 4\text{b}$ quantization-aware distillation solves the Clean-vs-Negation-vs-OOS tradeoff in one 4.40 MB model: **78.9 ± 1.4%** Clean+Trie EM across 3 seeds (best **80.4%**), record **62.0%** Multi-Arg EM, **70.3%** Real Whisper ASR EM, **75–83%** Negation safety, **84.4%** CLINC OOS, **0.70** INT4 BPB, and **3.08×** lossless 582/582 bit-exact `MTP-3` decode pass reduction.
- **Real Silicon Deployment:** Zero-dependency C99 `Q4_0` + `MTP-3` firmware ([tinytools_core.h](firmware/tinytools_esp32/tinytools_core.h)) runs all three release tiers directly on a **Seeed Studio XIAO ESP32-S3 Sense** (`TinyTools-1M`: **25.4 tok/s** / **722 ms/cmd** in `864 KB` PSRAM; `3M` & `8M`: **24/24 bit-exact** with PyTorch).

---

## Benchmark Summary (Simulated Group-64 INT4)

3-seed `mean ± std` (`s42–s44`, best seed in parentheses) on Amazon MASSIVE (582 test commands), Real Spoken-Audio Whisper ASR (`Kokoro-82M` → MEMS mic → `faster-whisper small.en`, 7.4% / 10.8% WER), CLINC150 OOS (500 queries), Negation/12, and held-out TinyStories INT4 BPB. All `MTP-3` release models are **582/582 (100%) bit-exact** with standard greedy decoding.

| Model Tier | INT4 Weights | Est. RAM | Clean+Trie EM | Tool Acc | Multi-Arg EM | Real ASR (Cln/Nsy) | Neg/12 | CLINC OOS | INT4 BPB ↓ | MTP-3 Pass↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TinyTools-8M`** | 4.40 MB | 5.46 MB | **78.9 ± 1.4%** *(80.4%)* | **91.1%** *(92.1%)* | **58.0 ± 3.5%** *(62.0%)* | **69.3 / 67.0%** *(70.3%)* | **77.8%** *(83.3%)* | **81.9%** *(84.4%)* | **0.73** *(0.70)* | **3.07×** |
| **`TinyTools-3M`** | 1.17 MB | 1.70 MB | **76.1 ± 1.2%** *(77.2%)* | **89.1%** *(90.0%)* | **52.7 ± 1.2%** *(54.0%)* | **67.3 / 64.4%** *(68.2%)* | 44.4% *(50.0%)* | 78.8% *(80.2%)* | **1.08** *(1.05)* | **3.05×** |
| **`TinyTools-1M`** | 0.36 MB | 0.64 MB | **74.0 ± 2.7%** *(76.1%)* | **88.1%** *(89.5%)* | **47.3 ± 3.1%** *(50.0%)* | **66.1 / 62.8%** *(68.9%)* | 0.0% | **80.1%** *(83.4%)* | **1.26** *(1.26)* | **3.01×** |

<p align="center">
  <img src="paper/figures/pareto_em_vs_mb.png" alt="Accuracy vs INT4 RAM Pareto Frontier" width="95%">
</p>

---

## Real Hardware Benchmarks — Seeed Studio XIAO ESP32-S3 Sense

Measured natively on **Dual-Core Xtensa LX7 @ 240 MHz, 8 MB OPI PSRAM, 8 MB Flash** over 24 stratified MASSIVE prompts using our portable scalar C99 engine (`firmware/tinytools_esp32/tinytools_core.h`):

| Release Tier | Prebuilt `.ttbin` | Flash Load | Used PSRAM (Free) | Used SRAM | Std Decode | Std Latency | Q8_0-act | MTP-3 Pass↓ / Scalar Wall | On-Chip Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`TinyTools-1M`** | `330.9 KB` | 36.2 ms | 864 KB *(7.15 MB)* | 13.9 KB | **25.39 tok/s** | **722 ms/cmd** | 24.82 tok/s | 2.02× / 0.69× | 21/24 ref · 24/24 MTP |
| **`TinyTools-3M`** | `1.10 MB` | 123.3 ms | 2.16 MB *(5.84 MB)* | 18.4 KB | **8.57 tok/s** | **2.27 s/cmd** | 8.58 tok/s | 2.36× / 0.81× | **24/24 ref** · 24/24 MTP |
| **`TinyTools-8M`** | `4.25 MB` | 479.4 ms | 6.31 MB *(1.69 MB)* | 35.4 KB | **2.36 tok/s** | 7.90 s/cmd | **2.41 tok/s** *(7.76 s)* | 2.50× / 0.84× | **24/24 ref** · **24/24 Q8 & MTP** |

Prebuilt `Q4_0` `.ttbin` binaries for all three tiers are included directly in [`firmware/prebuilt/`](firmware/prebuilt/).

---

## Repository Layout

```text
TinyTools/
├── paper/
│   ├── tinytools.pdf                  # Compiled standalone preprint (ResearchGate)
│   ├── tinytools.tex                  # LaTeX source + references.bib
│   └── figures/                       # All 6 publication vector PDF & PNG figures
├── src/
│   ├── tool_schema.py                 # Compact DSL grammar & 17-tool / 20-slot schema
│   ├── vocab_prune.py                 # Balanced byte-safe BPE pruning (merge closure)
│   ├── train_sft.py                   # Stage 1 SFT & CopyAug / CAD training
│   ├── run_bpb_preservation_study.py  # Stage 2 Healing + Replay + Forward KL + LoRA/Freeze
│   ├── constrained_decode.py          # 4-state <2 KB SpanTrie FSM decoder
│   ├── mtp_model.py                   # Lossless DeepSeek-V3-style MTP-3 heads
│   ├── qat.py                         # Group-64 STE Q4_0 fake quantization & QAD
│   ├── hnet_chunking.py               # Pure-PyTorch one-stage H-Net byte chunker
│   ├── evaluate.py                    # Exact match, slice, INT4/INT8 quant & BPB eval
│   └── helpers/                       # Branch A, Hero RelaxQAT, 3-seed, Real ASR & figure scripts
├── firmware/
│   ├── tinytools_esp32/               # Zero-dependency C99 Q4_0+MTP-3 runtime & Arduino sketch
│   └── prebuilt/                      # Ready-to-flash 1M / 3M / 8M .ttbin Q4_0 binaries
├── results/                           # Raw reproducible JSON logs for all paper tables
└── tests/
    └── test_core_invariants.py        # Data hygiene, quant, SpanTrie & MTP-3 invariant tests
```

---

## Quickstart

### 1. Environment & Invariant Tests
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Prepare Amazon MASSIVE smart-home splits
python src/prepare_data.py

# Run core invariant tests (tokenizer round-trip, split disjointness, SpanTrie, Q4_0, MTP-3)
python -m unittest tests/test_core_invariants.py -v
```

### 2. Reproduce Key Paper Experiments
```bash
# Stage 2 BPB-preservation ablation (R0–R8 at 4.00 MB INT4)
python src/run_bpb_preservation_study.py

# Clean-First + Masked-KL RelaxQAT unified Hero suite
python src/helpers/run_hero_tool_suite.py

# 3-seed validation (1M / 3M / 8M) + Soft-MTP A/B control
python src/helpers/run_release_multiseed.py

# Regenerate vector PDF & PNG figures directly from results/*.json
python src/helpers/generate_paper_figures_vector.py
```

### 3. Flash & Benchmark on Seeed Studio XIAO ESP32-S3 Sense
Requires `arduino-cli` with `esp32:esp32` core and `pyserial`:
```bash
# Compile sketch with custom 6.375 MB weights partition (OPI PSRAM + USB CDC enabled)
arduino-cli compile --profile xiao --output-dir /tmp/tt_build firmware/tinytools_esp32

# Flash sketch + prebuilt Q4_0 TinyTools-1M (or 3M / 8M) binary and capture serial telemetry
python firmware/tinytools_esp32/flash_and_capture.py \
    --build_dir /tmp/tt_build \
    --ttbin firmware/prebuilt/tinytools_1m_q4_0.ttbin \
    --port /dev/ttyACM0
```

---

## What's Next (`TinyTools-v2` & `TinyToolsTalk`)

This repository archives **TinyTools v1** (built on `TinyStories` GPT-Neo) matching Paper 1. Upcoming work — including **TinyTools-v2** (a purpose-built, teacher-distilled modern looped RoPE + GQA + SwiGLU microcontroller architecture) and **TinyToolsTalk** (an offline conversational companion robot brain with `≤ 64 KB` Flash episodic memory and `16 KB` Gated DeltaNet states) — will be released alongside Hugging Face weights in our follow-up paper.

---

## Citation

If you find TinyTools useful in your work, please cite:

```bibtex
@article{chanchien2026tinytools,
  title   = {TinyTools: Specializing Sub-10 MB Language Models for Embedded Tool-Calling on Microcontrollers},
  author  = {Chanchien, Gustavo S.},
  year    = {2026},
  month   = {December},
  doi     = {10.13140/RG.2.2.17187.69926},
  url     = {https://doi.org/10.13140/RG.2.2.17187.69926},
  note    = {ResearchGate Preprint. Code and ESP32-S3 firmware: \url{https://github.com/gustavochanchien/TinyTools}}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
