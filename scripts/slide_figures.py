#!/usr/bin/env python3
"""Draw the dynamic-partitioning slide figures: block diagrams and charts, SVG plus PNG.

    python3 scripts/slide_figures.py            # writes results/figures/slides/*.svg and *.png

Every number is a MEASURED board count or a Vivado report value (see results/report.md); the
LeNet + layer-mix chart is RTL simulation (results/m4.md) and says so. Timelines are schematic.
PNGs need rsvg-convert (brew install librsvg); without it only the SVGs are written.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "slides"

# ---------------------------------------------------------------- look
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
SURFACE = "#fbfbf8"
INK = "#1d2433"
MUTED = "#5b6473"
RULE = "#c9ced6"
A, A_L = "#257de0", "#d6e6fa"        # tenant A / "ours" in charts
B, B_L = "#f47230", "#fde1d3"        # tenant B
N, N_L = "#8a929e", "#e6e8ec"        # neutral: weight loads, baseline, idle
N_D = "#5b6473"                      # paper in charts

# ---------------------------------------------------------------- numbers (MEASURED unless noted)
CYC = {"Baseline (no partitioning)": 42864, "Paper": 30216, "Ours": 15662}   # board, two LeNet-5
OWN_FEED_NO_OVERLAP = 27365                                                  # board, ours mode 2, overlap off
UTIL = {"Baseline": 9.1, "Paper": 12.9, "Ours": 25.0}                         # % of 144 PEs busy
ENERGY = {"Baseline": 682.0, "Paper": 534.5, "Ours": 277.8}                   # uJ/inference, ESTIMATED power
LUTS = {"Baseline": 17271, "Paper": 24095, "Ours": 24346}                     # Vivado after routing
MIX = {"Sequential": 18071, "Paper-style": 15667, "Ours, dynamic": 14406, "Ours, equal": 14111}  # RTL sim


# ---------------------------------------------------------------- svg helpers
def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def doc(w: int, h: int, body: list[str], label: str) -> str:
    marks = "".join(
        f'<marker id="ah-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for k, c in (("ink", INK), ("a", A), ("b", B), ("n", N)))
    hatch = (f'<pattern id="hatch" width="12" height="12" patternUnits="userSpaceOnUse" '
             f'patternTransform="rotate(45)"><rect width="12" height="12" fill="{SURFACE}"/>'
             f'<line x1="0" y1="0" x2="0" y2="12" stroke="{RULE}" stroke-width="5"/></pattern>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{esc(label)}" font-family="{FONT}">'
            f'<defs>{marks}{hatch}</defs><rect width="{w}" height="{h}" fill="{SURFACE}"/>'
            + "".join(body) + "</svg>")


def rect(x, y, w, h, fill, stroke=None, rx=8, sw=2, dash=None):
    s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{s}{d}/>'


def text(x, y, s, size=26, anchor="middle", weight=400, fill=INK, italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{fill}"{st}>{esc(s)}</text>')


def lines(x, y, rows, size=24, gap=1.3, **kw):
    return "".join(text(x, y + i * size * gap, r, size=size, **kw) for i, r in enumerate(rows))


def arrow(x1, y1, x2, y2, color="ink", width=4, dash=None):
    c = {"ink": INK, "a": A, "b": B, "n": N}[color]
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}"{d} '
            f'marker-end="url(#ah-{color})"/>')


def path_arrow(d, color="ink", width=4, dash=None):
    c = {"ink": INK, "a": A, "b": B, "n": N}[color]
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{width}"{ds} marker-end="url(#ah-{color})"/>'


def array(x0, y0, cell, col_fill, rows=12, gap=4):
    """12 x 12 PEs; col_fill[c] = fill of column c (None = empty)."""
    out = []
    for c, f in enumerate(col_fill):
        for r in range(rows):
            out.append(rect(x0 + c * cell + gap / 2, y0 + r * cell + gap / 2, cell - gap, cell - gap,
                            f or "#ffffff", stroke=RULE, rx=3, sw=1))
    return "".join(out)


# ---------------------------------------------------------------- timelines (schematic)
KIND = {"load": (N_L, N, "load weights"), "A": (A, A, "A computes"), "B": (B, B, "B computes"),
        "wait": ("url(#hatch)", RULE, "waiting for the feed"), "drain": (N, N, "drain")}


def timeline(x, y, w, rows, span, row_h=46, label_w=150, title=None):
    out = []
    if title:
        out.append(text(x, y - 18, title, size=24, anchor="start", weight=600))
    sx = (w - label_w) / span
    for i, (lab, segs) in enumerate(rows):
        yy = y + i * (row_h + 14)
        out.append(text(x + label_w - 16, yy + row_h * 0.66, lab, size=22, anchor="end", fill=MUTED))
        out.append(f'<line x1="{x + label_w}" y1="{yy + row_h + 5}" x2="{x + w}" y2="{yy + row_h + 5}" '
                   f'stroke="{RULE}" stroke-width="2"/>')
        for a, b, k in segs:
            fill, stroke, _ = KIND[k]
            out.append(rect(x + label_w + a * sx + 1, yy, (b - a) * sx - 2, row_h, fill, stroke=stroke, rx=4, sw=1.5))
    return "".join(out), y + len(rows) * (row_h + 14)


def legend(x, y, kinds, size=22):
    out, cx = [], x
    for k in kinds:
        fill, stroke, lab = KIND[k]
        out.append(rect(cx, y - 18, 26, 22, fill, stroke=stroke, rx=4, sw=1.5))
        out.append(text(cx + 36, y, lab, size=size, anchor="start", fill=MUTED))
        cx += 36 + len(lab) * size * 0.52 + 34
    return "".join(out)


# ---------------------------------------------------------------- 1. baseline
def fig_baseline():
    b = []
    ax, ay, cell = 470, 170, 30
    aw = 12 * cell
    b.append(rect(ax + 30, 60, aw - 60, 56, N_L, stroke=N))
    b.append(text(ax + aw / 2, 97, "W buffer (weights)", size=24))
    b.append(arrow(ax + aw / 2, 118, ax + aw / 2, ay - 6, "n"))
    b.append(rect(150, ay + 120, 200, 120, N_L, stroke=N))
    b.append(lines(250, ay + 172, ["X buffer", "(inputs)"], size=24))
    for r in (1, 5, 10):
        b.append(arrow(352, ay + r * cell + cell / 2, ax - 6, ay + r * cell + cell / 2, "ink", 3))
    b.append(array(ax, ay, cell, [A_L] * 12))
    b.append(text(ax + aw / 2, ay + aw + 34, "12 × 12 systolic array: one network owns all 144 PEs", size=22, fill=MUTED))
    b.append(arrow(ax + aw / 2, ay + aw + 48, ax + aw / 2, ay + aw + 86, "ink"))
    b.append(rect(ax + 30, ay + aw + 90, aw - 60, 56, N_L, stroke=N))
    b.append(text(ax + aw / 2, ay + aw + 127, "requantize → Y buffer", size=24))

    tl, end = timeline(960, 250, 560, [("array", [(0, 5, "A"), (5, 10, "B")])], 10, title="Schedule (schematic)")
    b.append(tl)
    b.append(text(1110 + 412 * 0.25, end - 32, "A: 5 layers", size=22, fill="#ffffff", weight=600))
    b.append(text(1110 + 412 * 0.75, end - 32, "B: 5 layers", size=22, fill="#ffffff", weight=600))
    b.append(lines(960, end + 40, ["One network at a time.", "Each pass pays ~43 fixed cycles",
                                   "(load weights, fill, drain), and",
                                   "LeNet’s layers are small, so the",
                                   "array mostly waits."], size=24, anchor="start", fill=MUTED))
    b.append(text(800, 860, "Two LeNet-5: 42,864 cycles  ·  PE utilization 9.1%  (board, 50 MHz)",
                  size=28, weight=600))
    return doc(1600, 900, b, "Baseline: one 12 by 12 array, one network at a time, 42,864 cycles for two LeNet-5")


# ---------------------------------------------------------------- 2 / 3. paper vs ours
def array_split(b, ax, ay, cell):
    b.append(array(ax, ay, cell, [A_L] * 6 + [B_L] * 6))
    aw = 12 * cell
    b.append(text(ax + 3 * cell, ay - 14, "A: columns 0–5", size=22, fill=A, weight=600))
    b.append(text(ax + 9 * cell, ay - 14, "B: columns 6–11", size=22, fill=B, weight=600))
    return aw


def fig_paper():
    b = []
    ax, ay, cell = 520, 190, 30
    aw = array_split(b, ax, ay, cell)
    b.append(text(ax + aw / 2, 92, "Weights and partial sums share wires:", size=22, fill=MUTED))
    b.append(text(ax + aw / 2, 122, "no weight load while computing", size=22, fill=MUTED))
    # one shared feed with a select
    b.append(rect(90, ay + 70, 170, 70, A_L, stroke=A))
    b.append(text(175, ay + 114, "X of A", size=24))
    b.append(rect(90, ay + 220, 170, 70, B_L, stroke=B))
    b.append(text(175, ay + 264, "X of B", size=24))
    b.append(f'<path d="M300,{ay + 90} L370,{ay + 120} L370,{ay + 240} L300,{ay + 270} Z" fill="{N_L}" stroke="{INK}" stroke-width="2"/>')
    b.append(text(335, ay + 186, "sel", size=20, fill=MUTED))
    b.append(arrow(262, ay + 105, 300, ay + 105, "a", 3))
    b.append(arrow(262, ay + 255, 300, ay + 255, "b", 3))
    for r in (1, 6, 10):
        b.append(arrow(372, ay + r * cell + cell / 2, ax - 6, ay + r * cell + cell / 2, "ink", 3))
    b.append(text(445, ay - 14, "one feed", size=22, weight=600))
    b.append(path_arrow(f"M{ax + 10},{ay + 8 * cell + 15} L{ax + 7 * cell},{ay + 8 * cell + 15}", "b", 5, "10 7"))
    b.append(text(ax + aw / 2, ay + aw + 36, "B’s inputs must pass through A’s columns,", size=22, fill=MUTED))
    b.append(text(ax + aw / 2, ay + aw + 64, "so only one network can stream at a time", size=22, fill=MUTED))

    rows = [("A cols", [(0, 2, "load"), (2, 6, "A"), (6, 7, "drain"), (7, 9, "load"), (9, 10, "wait"), (10, 14, "A"), (14, 15, "drain")]),
            ("B cols", [(0, 2, "load"), (2, 6, "wait"), (6, 10, "B"), (10, 11, "drain"), (11, 13, "load"), (13, 14, "wait"), (14, 18, "B")])]
    tl, end = timeline(1000, 300, 540, rows, 18, title="Schedule (schematic)")
    b.append(tl)
    b.append(lines(1000, end + 40, ["The two networks take turns:", "each runs on half the array."],
                   size=24, anchor="start", fill=MUTED))
    b.append(legend(220, 790, ["load", "A", "B", "wait", "drain"]))
    b.append(text(800, 860, "Two LeNet-5: 30,216 cycles  ·  PE utilization 12.9%  (board, 50 MHz)", size=28, weight=600))
    return doc(1600, 900, b, "Paper: columns split 6 and 6 with one shared input feed; the networks take turns; 30,216 cycles")


def fig_ours():
    b = []
    ax, ay, cell, gap = 510, 190, 30, 30
    b.append(array(ax, ay, cell, [A_L] * 6))
    b.append(array(ax + 6 * cell + gap, ay, cell, [B_L] * 6))
    aw = 12 * cell + gap
    b.append(text(ax + 3 * cell, ay - 14, "A: columns 0–5", size=22, fill=A, weight=600))
    b.append(text(ax + 9 * cell + gap, ay - 14, "B: columns 6–11", size=22, fill=B, weight=600))
    b.append(text(ax + aw / 2, 62, "Separate weight path + shadow registers:", size=22, fill=MUTED))
    b.append(text(ax + aw / 2, 92, "next weights load while this tile computes", size=22, fill=MUTED))
    b.append(rect(90, ay + 70, 170, 70, A_L, stroke=A))
    b.append(text(175, ay + 114, "X of A", size=24))
    for r in (1, 6, 10):
        b.append(arrow(262, ay + r * cell + cell / 2, ax - 6, ay + r * cell + cell / 2, "a", 3))
    b.append(text(445, ay - 14, "feed A", size=22, fill=A, weight=600))
    # feed B enters at the slice boundary through a 2:1 mux per row
    mx = ax + 6 * cell + gap / 2
    b.append(rect(mx - 9, ay - 2, 18, 12 * cell + 4, INK, rx=4))
    b.append(text(mx, ay - 52, "2:1 mux per row", size=20, fill=INK, weight=600))
    b.append(rect(90, ay + 12 * cell + 40, 170, 70, B_L, stroke=B))
    b.append(text(175, ay + 12 * cell + 84, "X of B", size=24))
    ah = 12 * cell
    b.append(path_arrow(f"M262,{ay + ah + 75} L{mx},{ay + ah + 75} L{mx},{ay + ah + 10}", "b", 4))
    b.append(text(ax + 3 * cell, ay + 12 * cell + 130, "feed B enters at B’s first column", size=22, fill=B, weight=600))

    rows = [("A cols", [(0, 2, "load"), (2, 6, "A"), (6, 10, "A"), (10, 14, "A")]),
            ("B cols", [(0, 2, "load"), (2, 6, "B"), (6, 10, "B"), (10, 14, "B")])]
    tl, end = timeline(1000, 300, 540, rows, 18, title="Schedule (schematic)")
    b.append(tl)
    b.append(lines(1000, end + 40, ["Both networks stream at once,", "and weight loads hide under",
                                    "compute after the first tile."], size=24, anchor="start", fill=MUTED))
    b.append(legend(220, 790, ["load", "A", "B"]))
    b.append(text(800, 860, "Two LeNet-5: 15,662 cycles  ·  PE utilization 25.0%  (board, 50 MHz)", size=28, weight=600))
    return doc(1600, 900, b, "Ours: a feed per partition through a 2 to 1 mux at B's first column; both stream at once; 15,662 cycles")


# ---------------------------------------------------------------- 4. shadow weights
def fig_shadow():
    b = []
    px, py, pw, ph = 140, 150, 520, 560
    b.append(rect(px, py, pw, ph, "#ffffff", stroke=INK, rx=14, sw=3))
    b.append(text(px + pw, py - 20, "One PE (processing element)", size=26, anchor="end", weight=600))
    # weight chain: in from top -> shadow -> out bottom; shadow -> active (swap)
    b.append(arrow(px + 120, 70, px + 120, py + 52, "n"))
    b.append(text(px + 130, 98, "next weights shift in", size=22, anchor="start", fill=MUTED))
    b.append(rect(px + 40, py + 56, 160, 70, N_L, stroke=N))
    b.append(text(px + 120, py + 100, "w_shadow", size=24, weight=600))
    b.append(arrow(px + 200, py + 91, px + 300, py + 91, "ink", 4))
    b.append(text(px + 250, py + 75, "swap", size=20, fill=MUTED))
    b.append(rect(px + 300, py + 56, 170, 70, A_L, stroke=A))
    b.append(text(px + 385, py + 100, "w_active", size=24, weight=600))
    b.append(path_arrow(f"M{px + 120},{py + 128} L{px + 120},{ph + py + 70}", "n"))
    b.append(text(px + 145, ph + py + 64, "to the PE below", size=22, anchor="start", fill=MUTED))
    # datapath
    b.append(f'<circle cx="{px + 385}" cy="{py + 260}" r="42" fill="#ffffff" stroke="{INK}" stroke-width="3"/>')
    b.append(text(px + 385, py + 272, "×", size=40))
    b.append(arrow(px + 385, py + 128, px + 385, py + 214))
    b.append(arrow(30, py + 260, px + 339, py + 260))
    b.append(text(60, py + 245, "x in", size=22, anchor="start", fill=MUTED))
    b.append(f'<circle cx="{px + 385}" cy="{py + 420}" r="42" fill="#ffffff" stroke="{INK}" stroke-width="3"/>')
    b.append(text(px + 385, py + 433, "+", size=40))
    b.append(arrow(px + 385, py + 304, px + 385, py + 374))
    b.append(arrow(px + pw + 70, py + 420, px + 431, py + 420))
    b.append(text(px + pw + 12, py + 400, "partial sum in", size=22, anchor="start", fill=MUTED))
    b.append(arrow(px + 385, py + 464, px + 385, py + ph + 60))
    b.append(text(px + 410, py + ph + 40, "partial sum out", size=22, anchor="start", fill=MUTED))

    rows1 = [("weights", [(0, 2, "load"), (6, 8, "load"), (12, 14, "load")]),
             ("array", [(2, 5, "A"), (5, 6, "drain"), (8, 11, "A"), (11, 12, "drain"), (14, 17, "A"), (17, 18, "drain")])]
    rows2 = [("weights", [(0, 2, "load"), (2, 4, "load"), (6, 8, "load")]),
             ("array", [(2, 5, "A"), (5, 6, "drain"), (6, 9, "A"), (9, 10, "drain"), (10, 13, "A"), (13, 14, "drain")])]
    t1, e1 = timeline(820, 220, 720, rows1, 18, title="Without overlap: load, compute, drain, repeat")
    t2, e2 = timeline(820, e1 + 90, 720, rows2, 18, title="With shadow weights: the next load hides under compute")
    b += [t1, t2, legend(970, e2 + 40, ["load", "A", "drain"])]
    b.append(lines(820, e2 + 110, ["Swap on the first safe clock edge:", "one edge earlier gives wrong outputs",
                                   "(a planted bug our testbench caught)."], size=24, anchor="start", fill=MUTED))
    b.append(text(800, 870, "One LeNet-5: 17,131 → 11,216 cycles (1.53×) from overlap alone  (board)", size=28, weight=600))
    return doc(1600, 900, b, "Shadow weights: the next tile's weights load during compute; 1.53 times faster on one LeNet-5")


# ---------------------------------------------------------------- 5. slices and modes
def strip(b, x, y, owners, cw=34, gap=4):
    for s, o in enumerate(owners):
        fill, stroke = {"A": (A_L, A), "B": (B_L, B), "-": ("#ffffff", RULE)}[o]
        for c in range(3):
            b.append(rect(x + (s * 3 + c) * cw + s * 14, y, cw - gap, 70, fill, stroke=stroke, rx=4, sw=1.5))
        b.append(text(x + s * (3 * cw + 14) + 1.5 * cw - 2, y + 46, o if o != "-" else "", size=24,
                      fill={"A": A, "B": B, "-": MUTED}[o], weight=700))
    return x + 4 * 3 * cw + 3 * 14


def fig_slices():
    b = []
    b.append(text(800, 70, "The array as 4 slices of 3 columns.  A takes slices from the left, B from the right.",
                  size=28, weight=600))
    sx = 560
    modes = [("Mode 0  sequential", ["A", "A", "A", "A"], [0], "A first owns all 4; B waits its turn"),
             ("Mode 1  paper-style", ["A", "A", "B", "B"], [0], "2 + 2, ONE shared feed, no overlap"),
             ("Mode 2  equal", ["A", "A", "B", "B"], [0, 2], "2 + 2, a feed each, overlap on"),
             ("Mode 3  dynamic", ["A", "A", "A", "B"], [0, 3], "3 + 1 when A has > 2× B’s work")]
    y = 140
    for name, own, feeds, note in modes:
        b.append(text(sx - 120, y + 46, name, size=26, anchor="end", weight=600))
        end = strip(b, sx, y, own)
        for f in feeds:
            fx = sx + f * (3 * 34 + 14)
            col = "a" if own[f] == "A" else "b"
            if f == 0 and len(feeds) == 1 and own[-1] == "B":
                col = "ink"
            if f == 0:
                b.append(arrow(fx - 80, y + 35, fx - 6, y + 35, col, 4))
            else:                                  # B's own feed enters at its first slice, from below
                b.append(arrow(fx - 7, y + 122, fx - 7, y + 74, col, 4))
        b.append(text(end + 30, y + 46, note, size=24, anchor="start", fill=MUTED))
        y += 130
    b.append(rect(140, y + 10, 1320, 150, "#ffffff", stroke=RULE, rx=12))
    b.append(lines(800, y + 60, ["Dynamic rule (no divider needed):  A > 2·B → 3 + 1;   B > 2·A → 1 + 3;   else 2 + 2",
                                 "A tenant never gets more slices than it can use; the spare ones go to the other.",
                                 "Re-decided at every output tile, not once per layer."], size=24))
    return doc(1600, 900, b, "The four partition modes on 4 slices of 3 columns, and the dynamic split rule")


# ---------------------------------------------------------------- 6. handshake
def box(b, x, y, w, h, rows, fill="#ffffff", stroke=INK, size=22):
    b.append(rect(x, y, w, h, fill, stroke=stroke, rx=10))
    n = len(rows)
    y0 = y + h / 2 - (n - 1) * size * 0.65 + size * 0.35
    b.append(lines(x + w / 2, y0, rows, size=size))


def diamond(b, cx, cy, w, h, rows, size=22):
    b.append(f'<path d="M{cx},{cy - h / 2} L{cx + w / 2},{cy} L{cx},{cy + h / 2} L{cx - w / 2},{cy} Z" '
             f'fill="{N_L}" stroke="{INK}" stroke-width="2"/>')
    y0 = cy - (len(rows) - 1) * size * 0.65 + size * 0.35
    b.append(lines(cx, y0, rows, size=size))


def fig_handshake():
    b = []
    b.append(text(800, 60, "part_ctrl handshake, once per output tile of each network", size=28, weight=600))
    box(b, 60, 150, 250, 110, ["Tenant ready for", "its next tile"])
    b.append(arrow(312, 205, 372, 205))
    box(b, 375, 150, 260, 110, ["req + cap", "(slices it can use)"], fill=N_L, stroke=N)
    b.append(arrow(637, 205, 707, 205))
    diamond(b, 830, 205, 240, 150, ["Holds", "slices?"])
    # no -> grant
    b.append(arrow(830, 281, 830, 400))
    b.append(text(845, 350, "no", size=22, anchor="start", fill=MUTED, weight=600))
    box(b, 690, 405, 280, 130, ["Grant min(target, free)", "(at least 1, else wait;", "grows at a later tile)"], fill=A_L, stroke=A)
    # yes -> best == held?
    b.append(arrow(951, 205, 1060, 205))
    b.append(text(1000, 190, "yes", size=22, fill=MUTED, weight=600))
    diamond(b, 1190, 205, 260, 160, ["Best count", "= what it holds?"])
    b.append(arrow(1321, 205, 1395, 205))
    b.append(text(1355, 190, "yes", size=22, fill=MUTED, weight=600))
    box(b, 1398, 140, 180, 130, ["KEEP:", "carry on; next", "weights preload"], fill=A_L, stroke=A)
    b.append(arrow(1190, 286, 1190, 400))
    b.append(text(1205, 350, "no", size=22, anchor="start", fill=MUTED, weight=600))
    box(b, 1040, 405, 300, 130, ["RELEASE: finish tiles", "in flight, pulse rel,", "give back all slices"], fill=B_L, stroke=B)
    b.append(path_arrow("M1190,537 L1190,600 L505,600 L505,262", "ink", 3, "9 6"))
    b.append(text(850, 630, "ask again", size=22, fill=MUTED))
    b.append(rect(60, 690, 1480, 150, "#ffffff", stroke=RULE, rx=12))
    b.append(lines(800, 740, ["Target with both networks active:  mode 1 / 2 → 2 + 2;   mode 3 → 3 + 1, 1 + 3 or 2 + 2 from the work left;",
                              "mode 0 → whole array to the first.  Slices change hands only when nothing is in flight",
                              "(checked by assertions: one owner per slice, en / w_load / w_swap only from the owner)."], size=23))
    return doc(1600, 900, b, "The part_ctrl handshake: request, then keep, grant or release at every output tile")


# ---------------------------------------------------------------- charts
def hbar_chart(title, sub, data, colors, fmt, note, unit_max=None, extra=None, label="chart"):
    W, H = 1600, 300 + len(data) * 150 + 10
    b = [text(80, 80, title, size=34, anchor="start", weight=600), text(80, 124, sub, size=24, anchor="start", fill=MUTED)]
    x0, x1 = 480, 1330
    vmax = unit_max or max(data.values()) * 1.0
    y = 200
    bh, step = 96, 150
    for i, (k, v) in enumerate(data.items()):
        w = (x1 - x0) * v / vmax
        yy = y + i * step
        b.append(text(x0 - 24, yy + bh / 2 + 10, k, size=28, anchor="end"))
        r = 6
        b.append(f'<path d="M{x0},{yy} H{x0 + w - r} Q{x0 + w},{yy} {x0 + w},{yy + r} V{yy + bh - r} '
                 f'Q{x0 + w},{yy + bh} {x0 + w - r},{yy + bh} H{x0} Z" fill="{colors[i]}"/>')
        b.append(text(x0 + w + 18, yy + bh / 2 + 11, fmt(v), size=30, anchor="start", weight=600))
        if extra:
            b.append(text(x0 + w + 18, yy + bh / 2 + 44, extra[i], size=22, anchor="start", fill=MUTED))
    b.append(f'<line x1="{x0}" y1="{y - 20}" x2="{x0}" y2="{y + (len(data) - 1) * step + bh + 20}" stroke="{INK}" stroke-width="2"/>')
    b.append(text(80, H - 40, note, size=22, anchor="start", fill=MUTED))
    return doc(W, H, b, label)


def chart_cycles():
    ks = list(CYC)
    base = CYC[ks[0]]
    return hbar_chart("Two LeNet-5 networks at once: cycles to finish both", "lower is better",
                      CYC, [N_L, N_D, A], lambda v: f"{v:,}",
                      "MEASURED on the Zybo Z7-20 at 50 MHz; every layer’s output bit exact against the golden model.",
                      extra=[f"{base / v:.2f}× vs baseline" + ("" if k != "Ours" else f",  {CYC['Paper'] / v:.2f}× vs paper")
                             for k, v in CYC.items()],
                      label="Cycles for two LeNet-5: baseline 42,864, paper 30,216, ours 15,662")


def chart_util():
    return hbar_chart("Share of the 144 PEs doing useful work", "PE utilization, two LeNet-5 at once (higher is better)",
                      UTIL, [N_L, N_D, A], lambda v: f"{v:.1f}%",
                      "MACs ÷ (cycles × 144).  LeNet-5 = 281,640 MACs per inference.  Cycles MEASURED on the board.",
                      unit_max=30, label="PE utilization: baseline 9.1, paper 12.9, ours 25.0 percent")


def chart_energy():
    return hbar_chart("Energy per inference, whole chip", "µJ per LeNet-5 inference (lower is better)",
                      ENERGY, [N_L, N_D, A], lambda v: f"{int(v + 0.5):,} µJ",
                      "ESTIMATED: Vivado vectorless power (~1.77 W, 88% ARM + static) × MEASURED board time ÷ 2 inferences.",
                      label="Energy per inference: baseline 682, paper 535, ours 278 microjoules")


def chart_luts():
    return hbar_chart("What it costs: LUTs after place and route", "xc7z020 has 53,200 LUTs",
                      LUTS, [N_L, N_D, A], lambda v: f"{v:,}",
                      "MEASURED (Vivado). Ours vs paper: +251 LUTs, same 94 BRAM36 and 24 DSP, Fmax 60.5 vs 61.2 MHz (est.).",
                      extra=[f"{v / 53200:.0%} of the chip" for v in LUTS.values()],
                      label="LUTs: baseline 17,271, paper 24,095, ours 24,346")


def chart_mix():
    return hbar_chart("Two different networks: LeNet-5 + a layer mix", "cycles to finish both (lower is better)",
                      MIX, [N_L, N_D, A_L, A], lambda v: f"{v:,}",
                      "RTL SIMULATION (Verilator), not the board.  Dynamic widths lose to equal by 2%: the feed per tenant is the win.",
                      label="LeNet plus layer mix: sequential 18,071, paper-style 15,667, dynamic 14,406, equal 14,111")


def chart_waterfall():
    W, H = 1600, 880
    b = [text(80, 80, "Where the 1.93× over the paper comes from", size=34, anchor="start", weight=600),
         text(80, 124, "cycles for two LeNet-5 on the board (lower is better)", size=24, anchor="start", fill=MUTED)]
    y0, y1 = 720, 190            # y for 0 and for 32,000 cycles
    vmax = 32000
    Y = lambda v: y0 - (y0 - y1) * v / vmax
    cols = [("Paper", 0, CYC["Paper"], N_D, f"{CYC['Paper']:,}"),
            ("+ own feed", OWN_FEED_NO_OVERLAP, CYC["Paper"], A_L, f"−{CYC['Paper'] - OWN_FEED_NO_OVERLAP:,}  (1.10×)"),
            ("+ weight-load overlap", CYC["Ours"], OWN_FEED_NO_OVERLAP, A_L, f"−{OWN_FEED_NO_OVERLAP - CYC['Ours']:,}  (1.75×)"),
            ("Ours", 0, CYC["Ours"], A, f"{CYC['Ours']:,}")]
    x, bw, step = 220, 230, 330
    for i, (lab, lo, hi, col, val) in enumerate(cols):
        xx = x + i * step
        b.append(rect(xx, Y(hi), bw, Y(lo) - Y(hi), col, rx=4))
        b.append(text(xx + bw / 2, Y(hi) - 18, val, size=26, weight=600))
        b.append(text(xx + bw / 2, y0 + 44, lab, size=26))
        if i < 3:
            nxt = cols[i + 1]
            lv = lo if i in (1, 2) else hi
            b.append(f'<line x1="{xx + bw}" y1="{Y(lv)}" x2="{xx + step}" y2="{Y(lv)}" stroke="{MUTED}" stroke-width="2" stroke-dasharray="6 5"/>')
    b.append(f'<line x1="180" y1="{y0}" x2="1460" y2="{y0}" stroke="{INK}" stroke-width="2"/>')
    b.append(lines(80, H - 62, ["MEASURED on the board.  The middle step is ours with overlap off (27,365).",
                                "Other order: with overlap on in both, own feed alone is 1.23× (19,271 → 15,661, RTL simulation)."],
                   size=21, gap=1.4, anchor="start", fill=MUTED))
    return doc(W, H, b, "Waterfall: paper 30,216, own feed 27,365, plus overlap 15,662 cycles")


# ---------------------------------------------------------------- 13. how we found the gap
def fig_discovery():
    b = [text(800, 70, "How we found the gap and closed it", size=34, weight=600)]
    steps = [
        ("1  Model it", N_L, N, ["Python cycle model of", "the paper’s partitioning,", "cycle by cycle.", "", "Our RTL later beat it", "by 3–14%: the model", "is conservative."]),
        ("2  Find the gap", B_L, B, ["Swept 10,800 configs.", "One shared input feed:", "splitting was 25–36%", "SLOWER than running", "the networks one after", "the other."]),
        ("3  Fix it", A_L, A, ["A feed per partition", "(2:1 mux per row).", "", "Array busy only 9%:", "~43 fixed cycles a pass,", "so hide the weight load."]),
        ("4  Prove it", A, A, ["RTL bit exact (UVM).", "On the board:", "30,216 → 15,662 cycles", "", "1.93× faster than", "the paper."]),
    ]
    x, w, gap, y, h = 40, 340, 60, 140, 440
    for i, (title, fill, stroke, rows) in enumerate(steps):
        xx = x + i * (w + gap)
        dark = fill == A
        b.append(rect(xx, y, w, h, fill, stroke=stroke, rx=14, sw=3))
        b.append(text(xx + 28, y + 62, title, size=30, anchor="start", weight=700, fill="#ffffff" if dark else INK))
        b.append(f'<line x1="{xx + 28}" y1="{y + 88}" x2="{xx + w - 28}" y2="{y + 88}" '
                 f'stroke="{"#ffffff" if dark else stroke}" stroke-width="2"/>')
        b.append(lines(xx + 28, y + 140, rows, size=24, gap=1.45, anchor="start", fill="#ffffff" if dark else INK))
        if i < 3:
            b.append(arrow(xx + w + 6, y + h / 2, xx + w + gap - 6, y + h / 2, "ink", 5))
    b.append(lines(800, y + h + 70, ["With its own feed, the same split became 7–13% FASTER than one after the other (model).",
                              "Model numbers are ESTIMATES (batch 1, 8, 32; 2 and 4 networks). Board numbers are MEASURED."],
                   size=23, gap=1.45, fill=MUTED))
    return doc(1600, 760, b, "How we found the gap: model, find the shared-feed bottleneck, fix it, prove it on the board")


FIGS = {
    "01_baseline_array": fig_baseline, "02_paper_shared_feed": fig_paper, "03_ours_own_feed": fig_ours,
    "04_shadow_weights": fig_shadow, "05_slices_and_modes": fig_slices, "06_part_ctrl_handshake": fig_handshake,
    "07_chart_cycles": chart_cycles, "08_chart_waterfall": chart_waterfall, "09_chart_utilization": chart_util,
    "10_chart_luts": chart_luts, "11_chart_energy": chart_energy, "12_chart_dynamic_vs_equal": chart_mix,
    "13_how_we_found_the_gap": fig_discovery,
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    conv = shutil.which("rsvg-convert")
    for name, fn in FIGS.items():
        svg = OUT / f"{name}.svg"
        svg.write_text(fn())
        if conv:
            subprocess.run([conv, "-z", "2", "-o", str(OUT / f"{name}.png"), str(svg)], check=True)
    print(f"slide_figures.py: wrote {len(FIGS)} figures to {OUT}" + ("" if conv else " (SVG only: no rsvg-convert)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
