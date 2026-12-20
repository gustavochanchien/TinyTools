"""Generate crisp publication-ready vector PDF + 250 DPI PNG figures for TinyTools
directly from results/*.json without relying on system font-manager scans.

Produces (in both `figures/` and `paper/figures/`):
  1. clean_vs_asr_spectrum.{pdf,png}   — 8M INT4 Clean EM, ASR EM & TinyStories BPB
                                         contrasting Preserved 4k vs Naive 4k & spectrum
  2. pareto_em_vs_mb.{pdf,png}         — 1M/3M/8M INT4 Pareto frontier highlighting
                                         Preserved 4k (4.00 MB) and H-Net (4.14 MB)
  3. bpb_preservation_ablation.{pdf,png} — 2-panel BPB decomposition & 4.00 MB INT4
                                           course-method ablation (BalVocab/Heal/Replay/KL/LoRA/Freeze)
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
FIG_DIRS = [ROOT / "figures", ROOT / "paper" / "figures"]


def hex_rgb(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def ps_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class EPSCanvas:
    """Minimal high-precision vector EPS drawing helper."""

    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.ops: List[str] = [
            "%!PS-Adobe-3.0 EPSF-3.0",
            f"%%BoundingBox: 0 0 {int(math.ceil(width))} {int(math.ceil(height))}",
            "%%HiResBoundingBox: 0.00 0.00 " f"{width:.2f} {height:.2f}",
            "%%Creator: TinyTools Vector Figure Generator",
            "%%EndComments",
            "/setc { setrgbcolor } def",
            "/rectfill2 { 4 2 roll moveto 1 index 0 rlineto 0 exch rlineto neg 0 rlineto closepath fill } def",
            "/rectstroke2 { 4 2 roll moveto 1 index 0 rlineto 0 exch rlineto neg 0 rlineto closepath stroke } def",
            "/cshow { dup stringwidth pop 2 div neg 0 rmoveto show } def",
            "/rshow { dup stringwidth pop neg 0 rmoveto show } def",
            "1 setlinecap 1 setlinejoin",
            # White background
            f"1 1 1 setrgbcolor 0 0 {width:.2f} {height:.2f} rectfill",
        ]

    def color(self, hex_c: str) -> None:
        r, g, b = hex_rgb(hex_c)
        self.ops.append(f"{r:.4f} {g:.4f} {b:.4f} setc")

    def font(self, name: str, size: float) -> None:
        self.ops.append(f"/{name} findfont {size:.2f} scalefont setfont")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#222222",
        lw: float = 0.8,
        dash: str = "",
    ) -> None:
        self.ops.append("gsave")
        self.color(color)
        self.ops.append(f"{lw:.2f} setlinewidth")
        if dash:
            self.ops.append(f"[{dash}] 0 setdash")
        self.ops.append(f"newpath {x1:.2f} {y1:.2f} moveto {x2:.2f} {y2:.2f} lineto stroke")
        self.ops.append("grestore")

    def polyline(
        self,
        pts: List[Tuple[float, float]],
        color: str = "#8e44ad",
        lw: float = 1.8,
        dash: str = "",
    ) -> None:
        if len(pts) < 2:
            return
        self.ops.append("gsave")
        self.color(color)
        self.ops.append(f"{lw:.2f} setlinewidth")
        if dash:
            self.ops.append(f"[{dash}] 0 setdash")
        self.ops.append(f"newpath {pts[0][0]:.2f} {pts[0][1]:.2f} moveto")
        for x, y in pts[1:]:
            self.ops.append(f"{x:.2f} {y:.2f} lineto")
        self.ops.append("stroke grestore")

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "",
        stroke: str = "",
        lw: float = 0.6,
    ) -> None:
        if fill:
            self.ops.append("gsave")
            self.color(fill)
            self.ops.append(f"newpath {x:.2f} {y:.2f} moveto {w:.2f} 0 rlineto 0 {h:.2f} rlineto {-w:.2f} 0 rlineto closepath fill grestore")
        if stroke:
            self.ops.append("gsave")
            self.color(stroke)
            self.ops.append(f"{lw:.2f} setlinewidth")
            self.ops.append(f"newpath {x:.2f} {y:.2f} moveto {w:.2f} 0 rlineto 0 {h:.2f} rlineto {-w:.2f} 0 rlineto closepath stroke grestore")

    def rrect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        r: float = 5.0,
        fill: str = "",
        stroke: str = "",
        lw: float = 0.8,
    ) -> None:
        r = min(r, w / 2.0, h / 2.0)
        path = (
            f"newpath {x+r:.2f} {y:.2f} moveto "
            f"{x+w-r:.2f} {y:.2f} lineto {x+w:.2f} {y:.2f} {x+w:.2f} {y+r:.2f} {r:.2f} arcto pop pop pop pop "
            f"{x+w:.2f} {y+h-r:.2f} lineto {x+w:.2f} {y+h:.2f} {x+w-r:.2f} {y+h:.2f} {r:.2f} arcto pop pop pop pop "
            f"{x+r:.2f} {y+h:.2f} lineto {x:.2f} {y+h:.2f} {x:.2f} {y+h-r:.2f} {r:.2f} arcto pop pop pop pop "
            f"{x:.2f} {y+r:.2f} lineto {x:.2f} {y:.2f} {x+r:.2f} {y:.2f} {r:.2f} arcto pop pop pop pop closepath"
        )
        if fill:
            self.ops.append("gsave")
            self.color(fill)
            self.ops.append(f"{path} fill grestore")
        if stroke:
            self.ops.append("gsave")
            self.color(stroke)
            self.ops.append(f"{lw:.2f} setlinewidth {path} stroke grestore")

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#2c3e50",
        lw: float = 1.6,
        head: float = 6.0,
    ) -> None:
        ang = math.atan2(y2 - y1, x2 - x1)
        sx = x2 - head * 0.85 * math.cos(ang)
        sy = y2 - head * 0.85 * math.sin(ang)
        self.line(x1, y1, sx, sy, color=color, lw=lw)
        p1x = x2 - head * math.cos(ang - 0.48)
        p1y = y2 - head * math.sin(ang - 0.48)
        p2x = x2 - head * math.cos(ang + 0.48)
        p2y = y2 - head * math.sin(ang + 0.48)
        self.ops.append("gsave")
        self.color(color)
        self.ops.append(f"newpath {x2:.2f} {y2:.2f} moveto {p1x:.2f} {p1y:.2f} lineto {p2x:.2f} {p2y:.2f} lineto closepath fill grestore")

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 8.5,
        bold: bool = False,
        color: str = "#111111",
        align: str = "left",
        rotate: float = 0.0,
    ) -> None:
        fname = "Helvetica-Bold" if bold else "Helvetica"
        self.ops.append("gsave")
        self.color(color)
        self.font(fname, size)
        self.ops.append(f"{x:.2f} {y:.2f} moveto")
        if rotate:
            self.ops.append(f"{rotate:.1f} rotate")
        cmd = {"left": "show", "center": "cshow", "right": "rshow"}[align]
        self.ops.append(f"({ps_escape(s)}) {cmd}")
        self.ops.append("grestore")

    def marker(
        self,
        x: float,
        y: float,
        kind: str,
        size: float,
        fill: str,
        stroke: str = "#111111",
        lw: float = 0.65,
    ) -> None:
        self.ops.append("gsave")
        self.ops.append(f"{lw:.2f} setlinewidth")
        if kind == "o":
            self.ops.append(f"newpath {x:.2f} {y:.2f} {size:.2f} 0 360 arc closepath")
        elif kind == "s":
            s = size * 0.92
            self.ops.append(f"newpath {x-s:.2f} {y-s:.2f} moveto {2*s:.2f} 0 rlineto 0 {2*s:.2f} rlineto {-2*s:.2f} 0 rlineto closepath")
        elif kind == "D":
            s = size * 1.15
            self.ops.append(f"newpath {x:.2f} {y+s:.2f} moveto {x+s:.2f} {y:.2f} lineto {x:.2f} {y-s:.2f} lineto {x-s:.2f} {y:.2f} lineto closepath")
        elif kind == "^":
            s = size * 1.15
            self.ops.append(f"newpath {x:.2f} {y+s:.2f} moveto {x+s:.2f} {y-s*0.85:.2f} lineto {x-s:.2f} {y-s*0.85:.2f} lineto closepath")
        elif kind == "P":
            s = size * 1.05
            t = size * 0.36
            pts = [
                (x - t, y + s), (x + t, y + s), (x + t, y + t), (x + s, y + t),
                (x + s, y - t), (x + t, y - t), (x + t, y - s), (x - t, y - s),
                (x - t, y - t), (x - s, y - t), (x - s, y + t), (x - t, y + t),
            ]
            self.ops.append(f"newpath {pts[0][0]:.2f} {pts[0][1]:.2f} moveto")
            for px, py in pts[1:]:
                self.ops.append(f"{px:.2f} {py:.2f} lineto")
            self.ops.append("closepath")
        elif kind == "*":
            r_out = size * 1.38
            r_in = size * 0.56
            pts = []
            for k in range(10):
                ang = math.radians(90 + k * 36)
                r = r_out if k % 2 == 0 else r_in
                pts.append((x + r * math.cos(ang), y + r * math.sin(ang)))
            self.ops.append(f"newpath {pts[0][0]:.2f} {pts[0][1]:.2f} moveto")
            for px, py in pts[1:]:
                self.ops.append(f"{px:.2f} {py:.2f} lineto")
            self.ops.append("closepath")
        self.ops.append("gsave")
        self.color(fill)
        self.ops.append("fill grestore")
        self.color(stroke)
        self.ops.append("stroke grestore")

    def save(self, stem: str) -> None:
        eps_tmp = Path("/tmp") / f"{stem}.eps"
        eps_tmp.write_text("\n".join(self.ops) + "\n%%EOF\n", encoding="utf-8")
        for fdir in FIG_DIRS:
            fdir.mkdir(parents=True, exist_ok=True)
            pdf_out = fdir / f"{stem}.pdf"
            png_prefix = fdir / stem
            subprocess.run(
                [
                    "gs", "-q", "-dNOPAUSE", "-dBATCH", "-dEPSCrop",
                    "-sDEVICE=pdfwrite", f"-sOutputFile={pdf_out}", str(eps_tmp),
                ],
                check=True,
            )
            subprocess.run(
                ["pdftoppm", "-png", "-r", "250", "-singlefile", str(pdf_out), str(png_prefix)],
                check=True,
            )
        print(f"Generated {stem}.pdf and {stem}.png in both figures/ and paper/figures/")


def load_json(name: str) -> Dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: TinyStories-8M INT4 Across the Tokenization Spectrum + Preserved 4k
# ---------------------------------------------------------------------------
def build_clean_vs_asr_spectrum() -> None:
    bpb_study = load_json("bpb_preservation_study.json")
    r4 = bpb_study["runs"]["R4_bal_heal_replay_kl"]

    def mean_err(stems: List[str]) -> Tuple[float, float, float, float, float]:
        q4s = [load_json(f"{s}_qint4.json") for s in stems]
        qns = [load_json(f"{s}_qnone.json") for s in stems]
        c = [d["test_clean"]["overall"]["exact_match"] for d in q4s]
        a = [d["test_asr_typo"]["overall"]["exact_match"] for d in q4s]
        b = [d["general_domain_forgetting"]["tinystories_bpb"] for d in qns]
        cm, ce = sum(c) / len(c), (max(c) - min(c)) / 2.0
        am, ae = sum(a) / len(a), (max(a) - min(a)) / 2.0
        bm = sum(b) / len(b)
        return cm, ce, am, ae, bm

    groups = [
        (["JSON 50k", "19.7M params", "11.75 MB RAM"], *mean_err(["8m_json_v50k_s42", "8m_json_v50k_s43"]), False),
        (["Compact 50k", "19.7M params", "11.75 MB RAM"], *mean_err(["8m_compact_v50k_s42", "8m_compact_v50k_s43"]), False),
        (
            ["TinyTools* 4k", "7.90M params", "5.06 MB RAM"],
            r4["int4_unconstrained"]["clean_em"], 0.0,
            r4["int4_unconstrained"]["asr_em"], 0.0,
            r4["bpb_fp32"]["tinystories_bpb"],
            True,
        ),
        (["Unreg. 4k", "7.90M params", "5.06 MB RAM"], *mean_err(["8m_compact_v4096_s42"]), False),
        (["Unreg. 2k", "7.37M params", "4.77 MB RAM"], *mean_err(["8m_compact_v2048_s42", "8m_compact_v2048_s43"]), False),
        (["Flat 256B", "6.91M params", "4.50 MB RAM"], *mean_err(["8m_compact_byte256_s42", "8m_compact_byte256_s43"]), False),
        (["H-Net 256B", "8.17M params", "5.14 MB RAM"], *mean_err(["8m_compact_hnet256_s42", "8m_compact_hnet256_s43"]), False),
    ]

    W, H = 640.0, 314.0
    cv = EPSCanvas(W, H)
    x0, x1 = 48.0, 584.0
    y0, y1 = 52.0, 264.0
    pw, ph = x1 - x0, y1 - y0

    # Highlight background band behind Preserved 4k (index 2)
    step = pw / len(groups)
    hi_x = x0 + 2 * step
    cv.rect(hi_x + 3, y0, step - 6, ph, fill="#eafaf1", stroke="#82e0aa", lw=0.6)

    # Horizontal gridlines (left axis 0..95)
    for yv in [0, 20, 40, 60, 80]:
        yy = y0 + ph * (yv / 95.0)
        if yv > 0:
            cv.line(x0, yy, x1, yy, color="#d5d8dc", lw=0.6, dash="2 2")
        cv.line(x0 - 3.5, yy, x0, yy, color="#222222", lw=0.8)
        cv.text(x0 - 6, yy - 3, f"{yv}", size=8.0, align="right")

    # Right axis ticks (BPB 0..12)
    for bv in [0, 2, 4, 6, 8, 10, 12]:
        yy = y0 + ph * (bv / 12.0)
        cv.line(x1, yy, x1 + 3.5, yy, color="#7d3c98", lw=0.8)
        cv.text(x1 + 6, yy - 3, f"{bv}", size=8.0, color="#7d3c98", align="left")

    # Bars
    bw = 25.0
    bpb_pts: List[Tuple[float, float]] = []
    for idx, (lbls, cm, ce, am, ae, bm, is_hero) in enumerate(groups):
        cx = x0 + (idx + 0.5) * step
        c_col = "#1e8449" if is_hero else "#2980b9"
        a_col = "#d35400" if is_hero else "#e67e22"

        ch = ph * (cm / 95.0)
        ah = ph * (am / 95.0)
        cv.rect(cx - bw - 0.8, y0, bw, ch, fill=c_col, stroke="#1b2631", lw=0.55)
        cv.rect(cx + 0.8, y0, bw, ah, fill=a_col, stroke="#1b2631", lw=0.55)

        # Error bars if 2-seed
        if ce > 0:
            ex = cx - bw / 2.0 - 0.8
            ey_lo = y0 + ph * ((cm - ce) / 95.0)
            ey_hi = y0 + ph * ((cm + ce) / 95.0)
            cv.line(ex, ey_lo, ex, ey_hi, color="#111111", lw=0.9)
            cv.line(ex - 2.5, ey_lo, ex + 2.5, ey_lo, color="#111111", lw=0.9)
            cv.line(ex - 2.5, ey_hi, ex + 2.5, ey_hi, color="#111111", lw=0.9)
        if ae > 0:
            ex = cx + bw / 2.0 + 0.8
            ey_lo = y0 + ph * ((am - ae) / 95.0)
            ey_hi = y0 + ph * ((am + ae) / 95.0)
            cv.line(ex, ey_lo, ex, ey_hi, color="#111111", lw=0.9)
            cv.line(ex - 2.5, ey_lo, ex + 2.5, ey_lo, color="#111111", lw=0.9)
            cv.line(ex - 2.5, ey_hi, ex + 2.5, ey_hi, color="#111111", lw=0.9)

        cv.text(cx - bw / 2.0 - 0.8, y0 + ch + (6.5 if ce > 0 else 3.5), f"{cm:.1f}", size=7.4, bold=is_hero, color="#145a32" if is_hero else "#111111", align="center")
        cv.text(cx + bw / 2.0 + 0.8, y0 + ah + (10.5 if ae > 1.5 else (6.5 if ae > 0 else 3.5)), f"{am:.1f}", size=7.4, bold=is_hero, color="#935116" if is_hero else "#111111", align="center")

        # X labels
        for li, line_txt in enumerate(lbls):
            cv.text(
                cx,
                y0 - 11.5 - li * 9.5,
                line_txt,
                size=7.6,
                bold=(is_hero and li == 0),
                color="#145a32" if is_hero else "#111111",
                align="center",
            )

        by = y0 + ph * (bm / 12.0)
        bpb_pts.append((cx, by))

    # Purple dashed BPB forgetting curve
    cv.polyline(bpb_pts, color="#7d3c98", lw=1.9, dash="5 3")
    for idx, (px, py) in enumerate(bpb_pts):
        bm = groups[idx][5]
        is_hero = groups[idx][6]
        cv.marker(px, py, "D", 4.6 if is_hero else 3.9, fill="#2ecc71" if is_hero else "#8e44ad", stroke="#111111", lw=0.7)
        if is_hero:
            cv.rect(px - 22.0, py + 7.5, 44.0, 11.5, fill="#ffffff", stroke="#1e8449", lw=0.55)
            cv.text(px, py + 10.5, f"BPB {bm:.2f}", size=7.2, bold=True, color="#145a32", align="center")
        elif idx in (3, 5):
            cv.rect(px - 13.0, py + 7.0, 26.0, 10.5, fill="#ffffff", stroke="#af7ac5", lw=0.45)
            cv.text(px, py + 9.8, f"{bm:.2f}", size=6.9, bold=True, color="#6c3483", align="center")

    # Axes box
    cv.rect(x0, y0, pw, ph, stroke="#111111", lw=0.95)
    cv.text(W / 2.0, H - 14.0, "TinyStories-8M (INT4) Across the Tokenization Spectrum: Accuracy, Typo-Noise Robustness & Forgetting", size=10.2, bold=True, align="center")
    cv.text(14.5, (y0 + y1) / 2.0, "INT4 Exact Match (%)", size=9.0, align="center", rotate=90)
    cv.text(W - 11.5, (y0 + y1) / 2.0, "TinyStories BPB (Base 50k = 0.38)", size=8.8, color="#7d3c98", align="center", rotate=90)

    # Clean horizontal legend bar right above the plot area (never overlaps 9.97 BPB peak!)
    lx, ly, lw_box, lh_box = x0 + 14.0, y1 + 7.0, pw - 28.0, 20.0
    cv.rect(lx, ly, lw_box, lh_box, fill="#ffffff", stroke="#bdc3c7", lw=0.6)
    cv.rect(lx + 10, ly + 6.2, 11, 7.5, fill="#2980b9", stroke="#111111", lw=0.5)
    cv.text(lx + 25, ly + 7.2, "Clean EM% (Green = TinyTools 4k*)", size=7.4)
    cv.rect(lx + 188, ly + 6.2, 11, 7.5, fill="#e67e22", stroke="#111111", lw=0.5)
    cv.text(lx + 203, ly + 7.2, "Typo-Noise EM (%)", size=7.4)
    cv.line(lx + 324, ly + 10.0, lx + 338, ly + 10.0, color="#7d3c98", lw=1.7, dash="4 2")
    cv.marker(lx + 331, ly + 10.0, "D", 3.2, fill="#8e44ad", stroke="#111111", lw=0.5)
    cv.text(lx + 343, ly + 7.2, "TinyStories BPB (Forgetting, lower = better)", size=7.4, color="#6c3483")

    cv.text(x0 + 2, 7.0, "*TinyTools 4k (7.90M params, 4.00 MB INT4 / 5.06 MB RAM): 76.5% / 78.7% +SpanTrie Clean EM, 88.8% CLINC OOS, 0.65 FP32 / 0.70 INT4 BPB.", size=7.0, color="#145a32")
    cv.save("clean_vs_asr_spectrum")


# ---------------------------------------------------------------------------
# Figure 2: Pareto Frontier (1M/3M/8M INT4 Clean & ASR) highlighting Preserved 4k
# ---------------------------------------------------------------------------
def build_pareto() -> None:
    bpb_study = load_json("bpb_preservation_study.json")
    r4 = bpb_study["runs"]["R4_bal_heal_replay_kl"]

    # Collect seed-42 INT4 points across 1M / 3M / 8M using exact Eq. 1 Total Runtime RAM (MB)
    style = {
        "json_v50k": ("o", "#c0392b", "JSON SFT (50k BPE)"),
        "compact_v50k": ("s", "#2980b9", "Compact Tokens (50k BPE)"),
        "preserved_4k": ("^", "#1e8449", "TinyTools 4k (Stage 1+2)"),
        "compact_v2048": ("D", "#16a085", "Compact + Pruned 2k"),
        "compact_byte256": ("P", "#e67e22", "Compact + Flat 256B"),
        "compact_hnet256": ("*", "#8e44ad", "Compact + H-Net 256B"),
    }
    d_map = {"1m": 64, "3m": 128, "8m": 256}
    v_map = {"json_v50k": 50257, "compact_v50k": 50298, "compact_v2048": 2089, "compact_byte256": 297, "compact_hnet256": 297}

    def fmt_p(p_m: float) -> str:
        return f"{p_m:.2f}M" if p_m < 1.0 else f"{p_m:.1f}M"

    pts_list = []
    for scale in ["1m", "3m", "8m"]:
        for key in ["json_v50k", "compact_v50k", "compact_v2048", "compact_byte256", "compact_hnet256"]:
            p = RES_DIR / f"{scale}_{key}_s42_qint4.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            n_params = d["memory"]["total_params"]
            kv = 2 * 8 * d_map[scale] * 128 * 2
            ram_mb = (n_params * (0.5 + 2.0 / 64.0) + kv + 16 * v_map[key]) / (1024 ** 2)
            pts_list.append((
                scale.upper(),
                fmt_p(n_params / 1e6),
                key,
                ram_mb,
                d["test_clean"]["overall"]["exact_match"],
                d["test_asr_typo"]["overall"]["exact_match"],
            ))
    # Add our hero 8M TinyTools 4k (7.90M params, 4.00 MB weights / 5.06 MB RAM)
    pts_list.append((
        "8M*",
        "7.9M*",
        "preserved_4k",
        5.06,
        r4["int4_unconstrained"]["clean_em"],
        r4["int4_unconstrained"]["asr_em"],
    ))

    W, H = 680.0, 290.0
    cv = EPSCanvas(W, H)

    panels = [
        (46.0, 326.0, 68.0, 260.0, 4, (20.0, 88.0), "(a) Clean EM vs. INT4 RAM (Labeled by Params)", [20, 30, 40, 50, 60, 70, 80]),
        (382.0, 662.0, 68.0, 260.0, 5, (18.0, 58.0), "(b) Typo-Noise EM vs. INT4 RAM (Labeled by Params)", [20, 30, 40, 50]),
    ]

    for x0, x1, y0, y1, val_idx, (ymin, ymax), title, yticks in panels:
        pw, ph = x1 - x0, y1 - y0
        def tx(mb: float) -> float:
            return x0 + pw * ((mb + 0.35) / 13.0)
        def ty(v: float) -> float:
            return y0 + ph * ((v - ymin) / (ymax - ymin))

        # Feasible ESP32-S3 shaded zone (0..8 MB total RAM)
        cv.rect(tx(0.0), y0, tx(8.0) - tx(0.0), ph, fill="#eafaf1")

        # Grid
        for yv in yticks:
            yy = ty(yv)
            cv.line(x0, yy, x1, yy, color="#d5d8dc", lw=0.55, dash="2 2")
            cv.line(x0 - 3, yy, x0, yy, color="#222222", lw=0.75)
            cv.text(x0 - 5.5, yy - 2.8, f"{yv}", size=7.8, align="right")
        for xv in [0, 2, 4, 6, 8, 10, 12]:
            xx = tx(xv)
            cv.line(xx, y0, xx, y1, color="#d5d8dc", lw=0.55, dash="2 2")
            cv.line(xx, y0 - 3, xx, y0, color="#222222", lw=0.75)
            cv.text(xx, y0 - 11.5, f"{xv}", size=7.8, align="center")

        # Hardware PSRAM limits
        cv.line(tx(8.0), y0, tx(8.0), y1, color="#c0392b", lw=1.35, dash="4 3")
        cv.line(tx(2.0), y0, tx(2.0), y1, color="#7f8c8d", lw=1.1, dash="1.5 2.5")

        # Also plot +SpanTrie bonus triangle for TinyTools-8M 4k + new RelaxQAT+MTP-3 release leaders on Clean panel
        if val_idx == 4:
            px_t = tx(5.06)
            py_u = ty(r4["int4_unconstrained"]["clean_em"])
            py_t = ty(r4["int4_spantrie"]["clean_em"])
            cv.line(px_t, py_u, px_t, py_t, color="#1e8449", lw=1.2, dash="2 1.5")
            cv.marker(px_t, py_t, "^", 4.5, fill="#2ecc71", stroke="#145a32", lw=0.8)
            cv.text(px_t - 5.5, py_t - 1.5, "78.7%", size=6.3, bold=True, color="#145a32", align="right")

            ms_path = RES_DIR / "release_multiseed_results.json"
            if ms_path.exists():
                ms_sum = json.loads(ms_path.read_text(encoding="utf-8")).get("summary", {})
                hero_pts = [
                    ("TinyTools-1M", 0.64, "1M* 76.1%", -6.0, 8.0, "left"),
                    ("TinyTools-3M", 1.70, "3M* 77.2%", 6.0, 3.0, "left"),
                    ("TinyTools-8M", 5.46, "8M* 80.4%", 6.5, 2.5, "left"),
                ]
                for tk, r_mb, hlbl, hdx, hdy, halign in hero_pts:
                    vals = ms_sum.get(tk, {}).get("metrics", {}).get("clean_em_trie", {}).get("values", [])
                    if vals:
                        best_em = max(vals)
                        hpx, hpy = tx(r_mb), ty(best_em)
                        cv.marker(hpx, hpy, "*", 5.4, fill="#f1c40f", stroke="#145a32", lw=0.85)
                        cv.text(hpx + hdx, hpy + hdy, hlbl, size=6.4, bold=True, color="#7d6608", align=halign)

        # Points
        for sc, plbl, key, mb, c_em, a_em in pts_list:
            v = c_em if val_idx == 4 else a_em
            mk, col, _ = style[key]
            px, py = tx(mb), ty(v)
            sz = 5.4 if mk == "*" else (5.0 if key == "preserved_4k" else 4.2)
            cv.marker(px, py, mk, sz, fill=col, stroke="#111111", lw=0.6)

            # Careful non-overlapping label offsets
            dx, dy = 6.0, 2.5
            align = "left"
            if key == "preserved_4k":
                dx, dy, align = (-7.0, -3.5, "right") if val_idx == 4 else (7.0, 1.5, "left")
            elif sc == "8M" and key == "compact_v2048":
                dx, dy, align = (-6.5, -3.0, "right") if val_idx == 4 else (-6.5, -2.5, "right")
            elif sc == "3M" and key == "json_v50k":
                dx, dy = (6.0, -7.5) if val_idx == 4 else (6.0, 1.5)
            elif sc == "3M" and key == "compact_v50k":
                dx, dy = (6.5, 1.5) if val_idx == 4 else (6.5, -7.0)
            elif sc == "8M" and key == "json_v50k":
                dx, dy, align = (-6.5, -7.5, "right") if val_idx == 4 else (-6.5, 2.5, "right")
            elif sc == "8M" and key == "compact_v50k":
                dx, dy, align = (-6.5, 2.5, "right") if val_idx == 4 else (-6.5, -7.5, "right")
            elif sc == "1M" and key == "compact_v2048":
                dx, dy, align = (0.0, -10.5, "center") if val_idx == 4 else (0.0, -10.5, "center")
            elif sc == "3M" and key == "compact_v2048":
                dx, dy, align = (0.0, -11.5, "center") if val_idx == 4 else (6.0, 3.0, "left")
            elif sc == "1M" and key == "compact_v50k":
                dx, dy = (6.0, 2.5) if val_idx == 4 else (6.0, 2.0)
            elif sc == "1M" and key == "json_v50k":
                dx, dy = (6.0, -3.5) if val_idx == 4 else (6.0, -4.5)
            elif sc == "8M" and key == "compact_hnet256":
                dx, dy = 7.0, -2.5
            elif sc == "3M" and key == "compact_hnet256":
                dx, dy = 7.0, -2.5
            elif sc == "1M" and key == "compact_hnet256":
                dx, dy = (6.5, -2.5) if val_idx == 4 else (6.5, 2.5)
            elif sc == "1M" and key == "compact_byte256":
                dx, dy = 6.5, -3.0
            cv.text(px + dx, py + dy, plbl, size=6.8, bold=(key == "preserved_4k"), color="#145a32" if key == "preserved_4k" else "#222222", align=align)

        cv.rect(x0, y0, pw, ph, stroke="#111111", lw=0.9)
        cv.text((x0 + x1) / 2.0, y1 + 8.5, title, size=9.2, bold=True, align="center")
        cv.text((x0 + x1) / 2.0, y0 - 23.0, "Total INT4 Runtime RAM (MB)", size=8.6, align="center")
        cv.text(x0 - 30.0, (y0 + y1) / 2.0, "Exact Match (%)", size=8.6, align="center", rotate=90)

    # Bottom shared legend
    cv.rect(34.0, 6.0, 612.0, 33.0, fill="#ffffff", stroke="#bdc3c7", lw=0.65)
    leg_items = [
        ("o", "#c0392b", "JSON SFT (50k BPE)"),
        ("s", "#2980b9", "Compact Tokens (50k BPE)"),
        ("^", "#1e8449", "TinyTools 4k (Stage 1+2)"),
        ("D", "#16a085", "Compact + Pruned 2k"),
        ("P", "#e67e22", "Compact + Flat 256B"),
        ("*", "#8e44ad", "Compact + H-Net 256B"),
        ("dash_red", "#c0392b", "ESP32-S3 PSRAM (8 MB)"),
        ("dash_gray", "#7f8c8d", "ESP32-S2 PSRAM (2 MB)"),
    ]
    col_xs = [46.0, 185.0, 342.0, 506.0]
    for i, (mk, col, lbl) in enumerate(leg_items):
        cx = col_xs[i % 4]
        cy = 27.5 if i < 4 else 14.5
        if mk == "dash_red":
            cv.line(cx - 5, cy, cx + 9, cy, color=col, lw=1.4, dash="4 2")
        elif mk == "dash_gray":
            cv.line(cx - 5, cy, cx + 9, cy, color=col, lw=1.2, dash="1.5 2")
        else:
            cv.marker(cx + 2, cy, mk, 4.0 if mk != "*" else 4.8, fill=col, stroke="#111111", lw=0.55)
        cv.text(cx + 13.5, cy - 2.8, lbl, size=7.2)

    cv.save("pareto_em_vs_mb")


# ---------------------------------------------------------------------------
# Figure 3 (NEW): BPB-Preservation & Course-Method Ablation (All Exact 4.00 MB INT4)
# ---------------------------------------------------------------------------
def build_bpb_preservation_ablation() -> None:
    study = load_json("bpb_preservation_study.json")
    floors = study["diagnostics"]["pre_sft_floors"]
    runs = study["runs"]

    W, H = 680.0, 278.0
    cv = EPSCanvas(W, H)

    # --- Panel (a): BPB Decomposition Bar Chart (Pre-SFT -> Post-SFT) ---
    ax0, ax1, ay0, ay1 = 44.0, 304.0, 56.0, 244.0
    apw, aph = ax1 - ax0, ay1 - ay0

    bars_a = [
        (["Base 50k", "11.75 MB", "(FP32)"], 0.38, "#5d6d7e", False),
        (["Cmd. 4k", "Unhealed", "(0 SFT)"], floors["massive_4k_unhealed_fp32"]["tinystories_bpb"], "#e67e22", False),
        (["No Stage 2", "SFT", "(INT4)"], runs["R0_baseline_massive4k"]["bpb_int4"]["tinystories_bpb"], "#c0392b", False),
        (["Bal. 4k", "Unhealed", "(0 SFT)"], floors["balanced_4k_unhealed_fp32"]["tinystories_bpb"], "#52be80", False),
        (["Bal. 4k", "Healed", "(0 SFT)"], floors["balanced_4k_healed_fp32"]["tinystories_bpb"], "#27ae60", False),
        (["TinyTools", "8M (S1+2)", "(INT4)"], runs["R4_bal_heal_replay_kl"]["bpb_int4"]["tinystories_bpb"], "#1e8449", True),
    ]
    for yv in [0, 1, 2, 3, 4, 5]:
        yy = ay0 + aph * (yv / 5.7)
        if yv > 0:
            cv.line(ax0, yy, ax1, yy, color="#d5d8dc", lw=0.55, dash="2 2")
        cv.line(ax0 - 3, yy, ax0, yy, color="#222222", lw=0.75)
        cv.text(ax0 - 5.5, yy - 2.8, f"{yv}", size=7.8, align="right")

    step_a = apw / len(bars_a)
    for i, (lbls, val, col, hi) in enumerate(bars_a):
        cx = ax0 + (i + 0.5) * step_a
        bh = aph * (val / 5.7)
        bw = 26.0
        cv.rect(cx - bw / 2.0, ay0, bw, bh, fill=col, stroke="#111111", lw=0.9 if hi else 0.55)
        cv.text(cx, ay0 + bh + 4.0, f"{val:.2f}", size=7.6, bold=(hi or i == 2), color="#145a32" if hi else ("#922b21" if i == 2 else "#111111"), align="center")
        for li, t in enumerate(lbls):
            cv.text(cx, ay0 - 11.0 - li * 9.0, t, size=7.1, bold=(hi and li == 0), color="#145a32" if hi else "#222222", align="center")

    # Callout annotation: 7.1x lower BPB
    cv.text((ax0 + ax1) / 2.0 + 38, ay0 + aph * 0.72, "7.1x lower INT4 BPB", size=8.0, bold=True, color="#145a32", align="center")
    cv.text((ax0 + ax1) / 2.0 + 38, ay0 + aph * 0.64, "(4.99 -> 0.70, 0 extra bytes)", size=7.1, color="#1e8449", align="center")

    cv.rect(ax0, ay0, apw, aph, stroke="#111111", lw=0.9)
    cv.text((ax0 + ax1) / 2.0, ay1 + 9.0, "(a) Stage 1-2 Forgetting Decomposition", size=9.4, bold=True, align="center")
    cv.text(14.0, (ay0 + ay1) / 2.0, "TinyStories BPB (lower = better)", size=8.4, align="center", rotate=90)

    # --- Panel (b): 4.000 MB INT4 Trade-Off Across All Ablation Methods ---
    bx0, bx1, by0, by1 = 358.0, 662.0, 56.0, 244.0
    bpw, bph = bx1 - bx0, by1 - by0

    rows_b = [
        ("No Stage 2", runs["R0_baseline_massive4k"], False),
        ("+Bal. 4k", runs["R1_balvocab"], False),
        ("+Healing", runs["R2_balvocab_heal"], False),
        ("+Replay", runs["R3_bal_heal_replay"], False),
        ("TinyTools 8M", runs["R4_bal_heal_replay_kl"], True),
        ("LoRA r16", runs["R5_bal_heal_replay_lora"], False),
        ("Freeze 3L", runs["R6_bal_heal_replay_freeze_llrd"], False),
    ]

    # Left axis: Clean EM (+Trie) & CLINC OOS (%) 55..95; Right: BPB labels annotated cleanly
    for yv in [60, 70, 80, 90]:
        yy = by0 + bph * ((yv - 55.0) / 40.0)
        cv.line(bx0, yy, bx1, yy, color="#d5d8dc", lw=0.55, dash="2 2")
        cv.line(bx0 - 3, yy, bx0, yy, color="#222222", lw=0.75)
        cv.text(bx0 - 5.5, yy - 2.8, f"{yv}", size=7.8, align="right")

    step_b = bpw / len(rows_b)
    # Highlight R4 column
    cv.rect(bx0 + 4 * step_b + 1.5, by0, step_b - 3.0, bph, fill="#eafaf1", stroke="#82e0aa", lw=0.6)

    bw2 = 13.5
    for i, (lbl, rdata, hi) in enumerate(rows_b):
        cx = bx0 + (i + 0.5) * step_b
        cln = rdata["int4_spantrie"]["clean_em"]
        oos = rdata["int4_spantrie"]["clinc_oos"]
        bpb4 = rdata["bpb_int4"]["tinystories_bpb"]

        h_cln = bph * max(0.0, (cln - 55.0) / 40.0)
        h_oos = bph * max(0.0, (oos - 55.0) / 40.0)
        cv.rect(cx - bw2 - 0.6, by0, bw2, h_cln, fill="#1e8449" if hi else "#2980b9", stroke="#111111", lw=0.5)
        cv.rect(cx + 0.6, by0, bw2, h_oos, fill="#7d3c98" if hi else "#af7ac5", stroke="#111111", lw=0.5)

        cv.text(cx - bw2 / 2.0 - 0.6, by0 + h_cln + 2.8, f"{cln:.1f}", size=6.3, bold=hi, align="center")
        cv.text(cx + bw2 / 2.0 + 0.6, by0 + h_oos + 2.8, f"{oos:.1f}", size=6.3, bold=hi, color="#5b2c6f", align="center")

        # X label + BPB badge underneath
        parts = lbl.split(" ", 1)
        if len(parts) == 2:
            cv.text(cx, by0 - 10.5, parts[0], size=6.9, bold=hi, color="#145a32" if hi else "#111111", align="center")
            cv.text(cx, by0 - 19.5, parts[1], size=6.7, bold=hi, color="#145a32" if hi else "#222222", align="center")
        else:
            cv.text(cx, by0 - 15.0, lbl, size=6.9, bold=hi, color="#145a32" if hi else "#111111", align="center")
        b_col = "#145a32" if bpb4 < 1.0 else "#922b21"
        cv.text(cx, by0 - 29.0, f"BPB {bpb4:.2f}", size=6.4, bold=(bpb4 < 1.0), color=b_col, align="center")

    cv.rect(bx0, by0, bpw, bph, stroke="#111111", lw=0.9)
    cv.text((bx0 + bx1) / 2.0, by1 + 9.0, "(b) Stage 1-2 Ablation (7.90M Params, 5.06 MB RAM)", size=9.1, bold=True, align="center")
    cv.text(328.0, (by0 + by1) / 2.0, "INT4 +SpanTrie Score (%)", size=8.4, align="center", rotate=90)

    # Legend inside panel (b) top-left
    cv.rect(bx0 + 4, by1 - 24, 152, 20, fill="#ffffff", stroke="#bdc3c7", lw=0.55)
    cv.rect(bx0 + 9, by1 - 18, 9, 7, fill="#2980b9", stroke="#111111", lw=0.45)
    cv.text(bx0 + 21, by1 - 17, "Clean EM%", size=7.0)
    cv.rect(bx0 + 76, by1 - 18, 9, 7, fill="#af7ac5", stroke="#111111", lw=0.45)
    cv.text(bx0 + 88, by1 - 17, "CLINC OOS%", size=7.0, color="#5b2c6f")

    cv.text(44.0, 8.0, "All 7 variants have exact 7.90M params (5.06 MB INT4 RAM). Pre-SFT bars in (a) use FP32 BPB; post-SFT BPB values are INT4 (Table 3 reports both).", size=6.7, color="#333333")
    cv.save("bpb_preservation_ablation")


# ---------------------------------------------------------------------------
# Figure 0 (Method Overview): Unified TinyTools SFT & Deployment Pipeline
# ---------------------------------------------------------------------------
def build_method_pipeline() -> None:
    W, H = 720.0, 258.0
    cv = EPSCanvas(W, H)

    # Top title + pretrained backbone pill
    cv.text(14.0, H - 17.0, "TinyTools: SFT, Preservation & Deployment Pipeline (<8 MB PSRAM)", size=10.4, bold=True, color="#1b2631")
    cv.rrect(504.0, H - 25.0, 204.0, 18.0, r=4.0, fill="#fdedec", stroke="#c0392b", lw=0.8)
    cv.text(606.0, H - 18.5, "Input: 50k BPE (19.7M / 11.75 MB RAM)", size=7.2, bold=True, color="#922b21", align="center")

    # Three Stage Cards (y = 64..224, height = 160)
    card_y, card_h, hdr_h = 64.0, 160.0, 22.0
    cards = [
        (12.0, 218.0, "#1f618d", "#ebf5fb", "#d4e6f1", "STAGE 1: Representation Compression"),
        (251.0, 218.0, "#1e8449", "#eafaf1", "#d4efdf", "STAGE 2: Zero-RAM Distribution SFT"),
        (490.0, 218.0, "#6c3483", "#f5eef8", "#ebdef0", "STAGE 3: Deployment Reliability"),
    ]
    for cx, cw, hc, bc, pc, title in cards:
        cv.rrect(cx, card_y, cw, card_h, r=6.0, fill=bc, stroke=hc, lw=1.1)
        cv.rrect(cx, card_y + card_h - hdr_h, cw, hdr_h, r=5.0, fill=hc, stroke=hc, lw=0.8)
        cv.rect(cx, card_y + card_h - hdr_h, cw, 6.0, fill=hc)
        cv.text(cx + cw / 2.0, card_y + card_h - 14.5, title, size=8.4, bold=True, color="#ffffff", align="center")

    # Stage arrows between cards
    cv.arrow(231.0, card_y + 82.0, 250.0, card_y + 82.0, color="#1b2631", lw=1.8, head=6.5)
    cv.arrow(470.0, card_y + 82.0, 489.0, card_y + 82.0, color="#1b2631", lw=1.8, head=6.5)

    # --- Stage 1 Content ---
    x1 = 20.0
    cv.text(x1, 189.0, "1a. Semantically Init. Compact DSL", size=7.8, bold=True, color="#154360")
    cv.text(x1 + 4, 177.5, "- Replace 19-tok JSON with 41 atomic tokens:", size=7.0)
    cv.text(x1 + 8, 167.5, "<CALL> <TOOL:*> <SLOT:*> val </CALL>", size=6.7, bold=True, color="#1f618d")
    cv.text(x1 + 4, 157.0, "- Init wte[new] = mean(wte[English words])", size=7.0)

    cv.line(x1, 149.5, 222.0, 149.5, color="#aed6f1", lw=0.7)
    cv.text(x1, 138.0, "1b. Balanced Byte-Safe Vocab Pruning", size=7.8, bold=True, color="#154360")
    cv.text(x1 + 4, 126.5, "- Score: 0.5 p_MASSIVE + 0.5 p_TS-train", size=7.0)
    cv.text(x1 + 4, 116.5, "- Lock 256 raw bytes + BPE merge-tree", size=7.0)
    cv.text(x1 + 8, 106.5, "ancestors (0 <unk>, lossless round-trip)", size=7.0)
    cv.text(x1 + 4, 96.5, "- Slice tied wte rows -> V in {4096, 2048}", size=7.0)

    cv.rrect(20.0, 71.0, 202.0, 19.0, r=4.0, fill="#d4e6f1", stroke="#2980b9", lw=0.7)
    cv.text(121.0, 77.8, "7.90M / 5.06 MB RAM  (1M: 0.66M / 0.62 MB)", size=6.8, bold=True, color="#154360", align="center")

    # --- Stage 2 Content ---
    x2 = 259.0
    cv.text(x2, 189.0, "2a. Masked Post-Pruning Healing (24.5 s)", size=7.8, bold=True, color="#145a32")
    cv.text(x2 + 4, 177.5, "- 3 ep CLM on TS-train (3,285 x 256 blocks)", size=7.0)
    cv.text(x2 + 4, 167.5, "- Mask grad=0 & wd=0 on 41 tool rows", size=7.0)
    cv.text(x2 + 4, 157.0, "- Recalibrates pruned BPB: 0.66 -> 0.56 FP32", size=7.0)

    cv.line(x2, 149.5, 461.0, 149.5, color="#a9dfbf", lw=0.7)
    cv.text(x2, 138.0, "2b. Replay + Reference-LM KL SFT", size=7.8, bold=True, color="#145a32")
    cv.text(x2 + 4, 126.5, "- Freeze healed model as reference p_ref", size=7.0)
    cv.text(x2 + 4, 115.5, "L = L_tool + 0.25 L_replay + 0.20 KL(p_ref || p)", size=6.7, bold=True, color="#145a32")
    cv.text(x2 + 4, 105.0, "- Full-weight updates (beats LoRA/Freeze)", size=7.0)
    cv.text(x2 + 4, 95.5, "- Replay-only KL when CopyAug is enabled", size=7.0)

    cv.rrect(259.0, 71.0, 202.0, 19.0, r=4.0, fill="#d4efdf", stroke="#1e8449", lw=0.7)
    cv.text(360.0, 77.8, "Discard p_ref -> +0 params / +0 bytes RAM", size=6.9, bold=True, color="#145a32", align="center")

    # --- Stage 3 Content ---
    x3 = 498.0
    cv.text(x3, 189.0, "3a. 4-State Prompt-Span Trie FSM", size=7.8, bold=True, color="#4a235a")
    cv.text(x3 + 4, 177.5, "- <2 KB RAM, 0 params, 100% valid syntax", size=7.0)
    cv.text(x3 + 4, 167.5, "- Tool/slot keys free; slot values masked", size=7.0)
    cv.text(x3 + 8, 157.0, "to contiguous input word-span trie T(x)", size=7.0)

    cv.line(x3, 149.5, 700.0, 149.5, color="#d2b4de", lw=0.7)
    cv.text(x3, 138.0, "3b. Open-Vocab & Typo-Noise Branches", size=7.8, bold=True, color="#4a235a")
    cv.text(x3 + 4, 126.5, "- Optional CopyAug: 650+165 nonce rows", size=7.0)
    cv.text(x3 + 8, 116.5, "(unseen-entity copying 0/12 -> 8/12)", size=7.0)
    cv.text(x3 + 4, 106.0, "- Drop-in H-Net 256B Branch (V=256):", size=7.0)
    cv.text(x3 + 8, 96.0, "8.17M / 5.14 MB RAM for typo-noisy input", size=7.0)

    cv.rrect(498.0, 71.0, 202.0, 19.0, r=4.0, fill="#ebdef0", stroke="#6c3483", lw=0.7)
    cv.text(599.0, 77.8, "Q4_0 INT4 Deploy: 0.62 - 5.14 MB RAM", size=6.9, bold=True, color="#4a235a", align="center")

    # --- Bottom Sub-Bar: Left = 4-State FSM Trace, Right = H-Net 1-Stage Flow ---
    # Left box: 4-State Prompt-Span Trie FSM
    cv.rrect(12.0, 8.0, 424.0, 46.0, r=5.0, fill="#fdfefe", stroke="#7f8c8d", lw=0.8)
    cv.text(20.0, 42.5, "Stage 3a Detail: 4-State Prompt-Span Trie FSM (<2 KB RAM)", size=7.3, bold=True, color="#4a235a")
    fsm_nodes = [
        (20.0, 76.0, "S0: Start", "<CALL>|<NO>"),
        (114.0, 76.0, "S1: Tool", "<TOOL:*>"),
        (208.0, 86.0, "S2: Key/End", "<SLOT:*>|</CALL>"),
        (312.0, 114.0, "S3: Span Trie T(x)", "input word spans -> S2"),
    ]
    for nx, nw, ntitle, nsub in fsm_nodes:
        cv.rrect(nx, 13.0, nw, 25.0, r=3.5, fill="#f5eef8", stroke="#8e44ad", lw=0.75)
        cv.text(nx + nw / 2.0, 27.5, ntitle, size=6.8, bold=True, color="#4a235a", align="center")
        cv.text(nx + nw / 2.0, 17.5, nsub, size=6.1, color="#555555", align="center")
    cv.arrow(97.0, 25.5, 113.0, 25.5, color="#6c3483", lw=1.1, head=4.5)
    cv.arrow(191.0, 25.5, 207.0, 25.5, color="#6c3483", lw=1.1, head=4.5)
    cv.arrow(295.0, 25.5, 311.0, 25.5, color="#6c3483", lw=1.1, head=4.5)

    # Right box: H-Net Pure-PyTorch Speech Branch
    cv.rrect(446.0, 8.0, 262.0, 46.0, r=5.0, fill="#fdfefe", stroke="#7f8c8d", lw=0.8)
    cv.text(454.0, 42.5, "Stage 3b Detail: Pure-PyTorch H-Net Branch (V=256)", size=7.3, bold=True, color="#1f618d")
    h_nodes = [
        (453.0, 50.0, "Bytes", "Conv+GRU"),
        (513.0, 52.0, "Router p_t", "p_t >= 0.5"),
        (575.0, 56.0, "GPT-Neo", "Chunks M"),
        (641.0, 60.0, "EMA+STE", "Tool Call"),
    ]
    for nx, nw, ntitle, nsub in h_nodes:
        cv.rrect(nx, 13.0, nw, 25.0, r=3.5, fill="#ebf5fb", stroke="#2980b9", lw=0.75)
        cv.text(nx + nw / 2.0, 27.5, ntitle, size=6.7, bold=True, color="#154360", align="center")
        cv.text(nx + nw / 2.0, 17.5, nsub, size=6.0, color="#555555", align="center")
    cv.arrow(503.5, 25.5, 512.5, 25.5, color="#1f618d", lw=1.1, head=4.2)
    cv.arrow(565.5, 25.5, 574.5, 25.5, color="#1f618d", lw=1.1, head=4.2)
    cv.arrow(631.5, 25.5, 640.5, 25.5, color="#1f618d", lw=1.1, head=4.2)

    cv.save("tinytools_pipeline")


if __name__ == "__main__":
    build_method_pipeline()
    build_clean_vs_asr_spectrum()
    build_pareto()
    build_bpb_preservation_ablation()
