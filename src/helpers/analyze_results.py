"""Generate NeurIPS 2026 figures and tables for TinyTools.

Outputs:
  - results/SUMMARY.md
  - figures/pareto_em_vs_mb.png (+ .pdf)
  - figures/clean_vs_asr_spectrum.png (+ .pdf)
  - figures/slice_and_quant.png (+ .pdf)
  - figures/hnet_boundaries.png (+ .pdf)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def load_results(res_dir: Path) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for p in sorted(res_dir.glob("*.json")):
        if p.name.endswith(".boundaries.json"):
            continue
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


def save_both(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=250, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_stem.with_suffix('.png')} and .pdf")


def plot_pareto(results: Dict[str, Dict], fig_dir: Path) -> None:
    """Two-panel Pareto frontier: (a) Clean EM vs INT4 MB, (b) ASR/Typo EM vs INT4 MB."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=False)

    style_map = {
        "json_v50k": ("o", "#c0392b", "JSON SFT (50k BPE)"),
        "compact_v50k": ("s", "#2980b9", "Compact Tokens (50k BPE)"),
        "compact_v4096": ("^", "#27ae60", "Compact + Pruned BPE (4k)"),
        "compact_v2048": ("D", "#16a085", "Compact + Pruned BPE (2k)"),
        "compact_byte256": ("P", "#e67e22", "Compact + Flat 256-Byte"),
        "compact_hnet256": ("*", "#8e44ad", "Compact + H-Net Chunking (256B)"),
    }

    configs = [
        (axes[0], "test_clean", "(a) Clean Test Exact Match vs. INT4 Size", (20, 82)),
        (axes[1], "test_asr_typo", "(b) Noisy ASR/Typo Exact Match vs. INT4 Size", (18, 60)),
    ]

    for ax, split_key, title, ylim in configs:
        plotted_labels = set()
        for name, data in sorted(results.items()):
            if not name.endswith("_qint4") or "_s43_" in name or name.startswith("base_"):
                continue
            matched = next((k for k in style_map if k in name), None)
            if matched is None:
                continue
            marker, color, label = style_map[matched]
            x_mb = data["memory"]["int4_mb"]
            y_em = data[split_key]["overall"]["exact_match"]
            scale_tag = name.split("_")[0].upper()

            ax.scatter(
                x_mb,
                y_em,
                marker=marker,
                color=color,
                s=135 if marker == "*" else 72,
                label=label if label not in plotted_labels else None,
                edgecolors="black",
                linewidths=0.55,
                zorder=5,
            )
            plotted_labels.add(label)

            # Clean per-point label offsets to avoid any overlaps
            dx, dy = 6, 3
            if scale_tag == "1M" and "v2048" in name:
                dx, dy = 7, -9
            elif scale_tag == "8M" and "v2048" in name:
                dx, dy = -18, -3
            elif scale_tag == "8M" and "v4096" in name:
                dx, dy = 5, 5
            elif scale_tag == "3M" and "json" in name:
                dx, dy = 6, -9
            elif scale_tag == "3M" and "compact_v50k" in name:
                dx, dy = 6, 4
            elif scale_tag == "8M" and "json" in name:
                dx, dy = -22, -10 if split_key == "test_clean" else 5
            elif scale_tag == "8M" and "compact_v50k" in name:
                dx, dy = -22, 6 if split_key == "test_clean" else -10
            ax.annotate(scale_tag, (x_mb, y_em), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color="#222")

        ax.axvline(8.0, color="#c0392b", linestyle="--", linewidth=1.4, label="ESP32-S3 PSRAM (8 MB)")
        ax.axvline(2.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="ESP32-S2 PSRAM (2 MB)")
        ax.axvspan(0, 8.0, color="#2ecc71", alpha=0.05)
        ax.set_xlim(-0.3, 10.9)
        ax.set_ylim(*ylim)
        ax.set_xlabel("INT4 Weight Footprint (MB)")
        ax.set_ylabel("Exact Match (%)")
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09), frameon=True)
    fig.tight_layout()
    save_both(fig, fig_dir / "pareto_em_vs_mb")


def plot_clean_vs_asr_spectrum(results: Dict[str, Dict], fig_dir: Path) -> None:
    """Bar chart on TinyStories-8M (FP32, averaged across seeds where available) across
    the full tokenization spectrum, plus BPB forgetting line on secondary axis.
    """
    groups = [
        ("JSON\n50k BPE\n(9.98 MB)", ["8m_json_v50k_s42_qnone", "8m_json_v50k_s43_qnone"]),
        ("Compact\n50k BPE\n(9.99 MB)", ["8m_compact_v50k_s42_qnone", "8m_compact_v50k_s43_qnone"]),
        ("Compact\n4k BPE\n(4.00 MB)", ["8m_compact_v4096_s42_qnone"]),
        ("Compact\n2k BPE\n(3.74 MB)", ["8m_compact_v2048_s42_qnone", "8m_compact_v2048_s43_qnone"]),
        ("Compact\nFlat 256B\n(3.50 MB)", ["8m_compact_byte256_s42_qnone", "8m_compact_byte256_s43_qnone"]),
        ("Compact\nH-Net 256B\n(4.14 MB)", ["8m_compact_hnet256_s42_qnone", "8m_compact_hnet256_s43_qnone"]),
    ]

    labels, clean_means, clean_errs, asr_means, asr_errs, bpb_means = [], [], [], [], [], []
    for lbl, keys in groups:
        present = [results[k] for k in keys if k in results]
        if not present:
            continue
        c_vals = [d["test_clean"]["overall"]["exact_match"] for d in present]
        a_vals = [d["test_asr_typo"]["overall"]["exact_match"] for d in present]
        b_vals = [d["general_domain_forgetting"]["tinystories_bpb"] for d in present]
        labels.append(lbl)
        clean_means.append(float(np.mean(c_vals)))
        clean_errs.append((max(c_vals) - min(c_vals)) / 2.0 if len(c_vals) > 1 else 0.0)
        asr_means.append(float(np.mean(a_vals)))
        asr_errs.append((max(a_vals) - min(a_vals)) / 2.0 if len(a_vals) > 1 else 0.0)
        bpb_means.append(float(np.mean(b_vals)))

    x = np.arange(len(labels))
    w = 0.35
    fig, ax1 = plt.subplots(figsize=(8.6, 4.2))
    b1 = ax1.bar(x - w / 2, clean_means, width=w, yerr=clean_errs, capsize=3,
                 label="Clean MASSIVE Test EM (%)", color="#2980b9", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, asr_means, width=w, yerr=asr_errs, capsize=3,
                 label="Noisy ASR / Typo Test EM (%)", color="#e67e22", edgecolor="black", linewidth=0.5)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 1.4),
                         ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Exact Match (%)")
    ax1.set_ylim(0, 95)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    ax2 = ax1.twinx()
    ax2.plot(x, bpb_means, color="#8e44ad", marker="D", linewidth=1.8, markersize=5.5,
             linestyle="--", label="TinyStories BPB (Forgetting ↑)")
    ax2.set_ylabel("General-Domain Bits-Per-Byte (Base = 0.38)", color="#8e44ad")
    ax2.tick_params(axis="y", labelcolor="#8e44ad")
    ax2.set_ylim(0, 12.5)

    ax1.set_title("TinyStories-8M Across the Tokenization Spectrum: Accuracy, ASR Robustness & Forgetting")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, framealpha=0.92)
    fig.tight_layout()
    save_both(fig, fig_dir / "clean_vs_asr_spectrum")


def plot_slice_and_quant(results: Dict[str, Dict], fig_dir: Path) -> None:
    """Two-panel analysis:
      (a) Per-slice Clean EM on TinyStories-8M showing Multi-Arg gain & NoTool degradation
      (b) Quantization stability (FP32 -> INT8 -> INT4) contrasting 1M JSON cliff vs Compact/Pruned
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): Slice breakdown on 8M
    slice_keys = ["no_arg", "single_arg", "multi_arg", "no_tool"]
    slice_labels = ["No-Arg\n(n=200)", "Single-Arg\n(n=216)", "Multi-Arg\n(n=50)", "No-Tool\n(n=116)"]
    slice_models = [
        ("8m_json_v50k_s42_qnone", "JSON 50k", "#c0392b"),
        ("8m_compact_v50k_s42_qnone", "Compact 50k", "#2980b9"),
        ("8m_compact_v2048_s42_qnone", "Compact 2k (3.7MB)", "#16a085"),
        ("8m_compact_hnet256_s42_qnone", "H-Net 256B (4.1MB)", "#8e44ad"),
    ]
    x = np.arange(len(slice_keys))
    w = 0.19
    for idx, (mkey, lbl, color) in enumerate(slice_models):
        vals = [results[mkey]["test_clean"]["by_slice"][sk]["exact_match"] for sk in slice_keys]
        offset = (idx - 1.5) * w
        ax1.bar(x + offset, vals, width=w, label=lbl, color=color, edgecolor="black", linewidth=0.45)
    ax1.set_xticks(x)
    ax1.set_xticklabels(slice_labels)
    ax1.set_ylabel("Clean Exact Match (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("(a) Per-Slice Clean EM on TinyStories-8M")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(fontsize=7.6, loc="upper center", ncol=2, framealpha=0.95)

    # Panel (b): Quantization stability (FP32 -> INT8 -> INT4)
    q_x = [0, 1, 2]
    q_labels = ["FP32", "INT8\n(per-ch)", "INT4\n(Q4_0 g64)"]
    q_series = [
        ("8m_compact_v4096_s42", "8M Compact 4k (4.0 MB INT4)", "#27ae60", "^", "-"),
        ("8m_compact_hnet256_s42", "8M H-Net 256B (4.1 MB INT4)", "#8e44ad", "*", "-"),
        ("1m_compact_v2048_s42", "1M Compact 2k (0.34 MB INT4)", "#16a085", "D", "--"),
        ("1m_json_v50k_s42", "1M JSON 50k (1.90 MB INT4)", "#c0392b", "o", "--"),
    ]
    for stem, lbl, color, marker, ls in q_series:
        ys = [results[f"{stem}_q{q}"]["test_clean"]["overall"]["exact_match"] for q in ["none", "int8", "int4"]]
        ax2.plot(q_x, ys, label=lbl, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=7)
        ax2.annotate(f"{ys[-1]:.1f}%", (2, ys[-1]), xytext=(6, -3), textcoords="offset points", fontsize=8, color=color, fontweight="bold")

    ax2.set_xticks(q_x)
    ax2.set_xticklabels(q_labels)
    ax2.set_xlim(-0.2, 2.45)
    ax2.set_ylim(48, 80)
    ax2.set_ylabel("Clean Exact Match (%)")
    ax2.set_title("(b) Post-Training Quantization Stability")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=7.8, loc="lower left")

    fig.tight_layout()
    save_both(fig, fig_dir / "slice_and_quant")


def plot_hnet_boundaries(res_dir: Path, fig_dir: Path) -> None:
    """Visualize H-Net learned dynamic chunk boundaries on 3 real MASSIVE examples."""
    bpath = res_dir / "8m_compact_hnet256_s42_qnone.boundaries.json"
    if not bpath.exists():
        return
    bounds = json.loads(bpath.read_text(encoding="utf-8"))
    # Select 3 clear, illustrative device commands (patio light, coffee maker, alarm query)
    chosen_idxs = [0, 2, 3]
    selected = [bounds[i] for i in chosen_idxs if i < len(bounds)]

    fig, axes = plt.subplots(len(selected), 1, figsize=(10.5, 6.2))
    if len(selected) == 1:
        axes = [axes]

    for ax, ex in zip(axes, selected):
        # Show only the input prompt + tool output up to </CALL>
        tokens = ex["tokens"]
        probs = ex["boundary_probs"]
        b_flags = ex["boundaries"]

        xs = np.arange(len(tokens))
        colors = ["#8e44ad" if b else "#bdc3c7" for b in b_flags]
        ax.bar(xs, probs, color=colors, width=0.82, edgecolor="none")
        ax.axhline(0.5, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.75)

        disp_toks = [t.replace("\n", "\\n").replace("<TOOL:", "T:").replace("<SLOT:", "S:").replace(">", "") for t in tokens]
        ax.set_xticks(xs)
        ax.set_xticklabels(disp_toks, rotation=60, ha="right", fontsize=6.4)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("$p_t$")
        ax.set_title(
            f"Tool: {ex['tool']}  |  Compression: {ex['compression_ratio']:.2f}x  |  "
            f"Chunks: " + " | ".join(c.replace("\n", " ") for c in ex["chunks"][:12]) + (" ..." if len(ex["chunks"]) > 12 else ""),
            fontsize=8.2,
            loc="left",
        )

    p1 = mpatches.Patch(color="#8e44ad", label="Chunk Boundary ($b_t=1$)")
    p2 = mpatches.Patch(color="#bdc3c7", label="Merged into Chunk ($b_t=0$)")
    fig.suptitle("H-Net (TinyStories-8M, 4.14 MB INT4) Learned Byte-Level Dynamic Chunk Boundaries", fontsize=10.5, y=0.985)
    fig.legend(handles=[p1, p2], loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, fontsize=8.2, frameon=True)
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98, hspace=1.35)
    save_both(fig, fig_dir / "hnet_boundaries")


def write_summary_md(results: Dict[str, Dict], out_md: Path) -> None:
    lines = [
        "# TinyTools Complete Experiment Summary",
        "",
        "| Run | Quant | Params | Emb % | INT4 MB | Clean EM | Tool Acc | Arg F1 | Syn % | FT % | Toks | ASR EM | TS BPB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in sorted(results.items()):
        m = d["memory"]
        c = d["test_clean"]["overall"]
        a = d["test_asr_typo"]["overall"]
        ft = d["test_clean"]["false_trigger_rate_on_no_tool"]
        toks = d["test_clean"]["avg_output_tokens"]
        bpb = d.get("general_domain_forgetting", {}).get("tinystories_bpb", "-")
        lines.append(
            f"| `{name}` | {d['quant']} | {m['total_params']:,} | {m['embedding_pct']:.1f}% | "
            f"{m['int4_mb']:.2f} | {c['exact_match']:.1f} | {c['tool_acc']:.1f} | {c['arg_f1']:.1f} | "
            f"{c['syntax_valid']:.1f} | {ft:.1f} | {toks:.1f} | {a['exact_match']:.1f} | {bpb} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--figures_dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    results = load_results(args.results_dir)
    if not results:
        print("No result JSON files found.")
        return

    write_summary_md(results, args.results_dir / "SUMMARY.md")
    plot_pareto(results, args.figures_dir)
    plot_clean_vs_asr_spectrum(results, args.figures_dir)
    plot_slice_and_quant(results, args.figures_dir)
    plot_hnet_boundaries(args.results_dir, args.figures_dir)


if __name__ == "__main__":
    main()
