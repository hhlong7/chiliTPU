#!/usr/bin/env python3
"""Render the ChiliTPU demo video: two LeNet-5s go from the Arm core into the TPU and back.

    python3 scripts/tpu_video.py            # writes results/figures/video/chilliTPU_two_networks.mp4
                                            # and a 720p copy under 10 MB (_720p.mp4) for GitHub
    python3 scripts/tpu_video.py --still 30 # one PNG at t = 30 s, for checking the layout
    python3 scripts/tpu_video.py --html     # the same animation as a self-contained web page

Frames are SVG (drawn here), turned into PNG by rsvg-convert and into H.264 by
scripts/frames_to_mp4.swift (AVFoundation, macOS). No ffmpeg needed.

The video calls our hardware modes 2 (equal) and 3 (dynamic) "Mode 1" and "Mode 2".
Numbers: scores are the bit-exact INT8 model (golden.py, which the board matches bit for bit),
on MNIST test images 0 (a 7) and 1 (a 2). Totals are MEASURED on the board (results/board):
15,662 cycles for two LeNet-5s in both modes, 30,216 for the paper-style build. Per-layer timing
inside a run is the event model in tpu_video_sched.py, scaled to the measured total.
The second part swaps network B for the RTL layer mix (results/m4.md) to show the dynamic split moving.
Needs macOS, rsvg-convert and the Instrument Serif / Instrument Sans fonts (results/figures/video/README.md).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_video_sched as sched  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "figures" / "video" / "chilliTPU_two_networks.mp4"
W, H, FPS = 1920, 1080, 30

FONT = "Instrument Sans"             # everything that is not a heading or a big number
SERIF = "Instrument Serif"          # headings and big numbers; Regular (400) only, no bold
SURFACE, INK, MUTED, RULE = "#fbfbf8", "#1d2433", "#5b6473", "#c9ced6"
A, A_L = "#23395d", "#d2d7e0"
B, B_L = "#950606", "#efdada"
N, N_L = "#8a929e", "#e6e8ec"
COL = {"A": (A, A_L), "B": (B, B_L), "N": (N, N_L)}
IDLE = "#f1f2f4"                     # array cells no network owns

# ---------------------------------------------------------------- data
TOTAL = 15662                    # MEASURED: two LeNet-5, ours, equal and dynamic (results/board)
PAPER = 30216                    # MEASURED: paper-style build, same workload
# LeNet-5 (A) + layer mix (B), overlap on: cycle counts from results/m4.md. The team ran this
# pair on the board too; its log is not in the repo yet.
MIX_EQUAL, MIX_DYN, MIX_PAPER = 14111, 14406, 15667
CLOCK_MHZ = 50
REPO_URL = "github.com/hhlong7/chiliTPU"        # shown on the last card, for viewers outside the repo
SCORES = {"A": [-16, -9, 15, 13, -41, -41, -95, 78, -9, 11],     # image 0, label 7
          "B": [15, 39, 87, -9, -39, -29, -11, -34, 23, -79]}    # image 1, label 2


def load_images() -> dict[str, np.ndarray]:
    with np.load(REPO / "sw" / "fixtures" / "lenet5" / "test_images.npz") as d:
        x = d["x"]
    return {"A": x[0, 0], "B": x[1, 0]}


NETS = {"lenet": sched.LENET, "mix": sched.MIX}


def schedule(mode: str, net_b: str, scale_to: float | None = None) -> dict:
    """One run of the model: per tenant a log of (t0, t1, count, layer, kind), plus layers and work.

    scale_to: stretch the model's times so the run ends at this measured cycle count.
    """
    a, b, end = sched.simulate(mode, sched.LENET, NETS[net_b])
    k = scale_to / end if scale_to else 1.0
    nets = {"A": sched.LENET, "B": NETS[net_b]}
    return {"log": {n: [(t0 * k, t1 * k, c, L, kind) for t0, t1, c, L, kind in x.log] for n, x in (("A", a), ("B", b))},
            "total": end * k, "layers": {t: [L.name for L in nets[t]] for t in "AB"},
            "work": {t: [sched.work_from(nets[t], i) for i in range(len(nets[t]) + 1)] for t in "AB"}}


# ---------------------------------------------------------------- svg helpers
def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=22, fill=INK, anchor="middle", weight=400, opacity=1.0, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" opacity="{opacity:.3f}" {extra}>{esc(s)}</text>')


def serif(x, y, s, size=30, fill=INK, anchor="middle", opacity=1.0, italic=False):
    """Instrument Serif 400, for headings and big numbers."""
    style = ' font-style="italic"' if italic else ""
    return text(x, y, s, size, fill, anchor, 400, opacity, f'font-family="{SERIF}"{style}')


def rect(x, y, w, h, fill, stroke="none", rx=6, sw=2, opacity=1.0, extra=""):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity:.3f}" {extra}/>')


def line(x1, y1, x2, y2, color=INK, sw=3, opacity=1.0, head=False, dash=""):
    m = f' marker-end="url(#ah-{color[1:]})"' if head else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{sw}" opacity="{opacity:.3f}"{m}{d}/>')


def group(body: list[str], opacity: float) -> str:
    if opacity <= 0.001:
        return ""
    return f'<g opacity="{min(opacity, 1):.3f}">' + "".join(body) + "</g>"


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def ease(x: float) -> float:
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def seg(t: float, a: float, b: float) -> float:
    return clamp01((t - a) / (b - a))


def mix(c1: str, c2: str, f: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * clamp01(f)):02x}" for x, y in zip(a, b))


def image_svg(img: np.ndarray, x: float, y: float, px: float) -> str:
    out = [rect(x, y, 28 * px, 28 * px, "#ffffff", stroke=RULE, rx=4, sw=2)]
    for r in range(28):
        for c in range(28):
            v = float(img[r, c])
            if v > 0.08:
                out.append(f'<rect x="{x + c * px:.1f}" y="{y + r * px:.1f}" width="{px + 0.3:.1f}" '
                           f'height="{px + 0.3:.1f}" fill="{INK}" opacity="{v:.2f}"/>')
    return "".join(out)


# ---------------------------------------------------------------- layout
ARM = (40, 110, 560, 850)
BUS = (620, 110, 80, 850)
PL = (720, 110, 1160, 850)
CARD_Y = {"A": 230, "B": 590}
CARD_H = 330
REGS = (744, 200, 262, 190)
REG_ROWS = ["MODE", "START", "DONE", "CYCLES"]
BUF_Y = {"A": 412, "B": 652}
BUF_H = 200
CHIPS = ["W", "X", "bias", "Y"]
PCTRL = (1040, 200, 816, 110)
AX0, AY0, CELL, SGAP = 1110, 352, 30, 10
GANTT = (1110, 790, 730)


def chip_xy(t: str, name: str) -> tuple[float, float]:
    i = CHIPS.index(name)
    return 762 + i * 60 + 26, BUF_Y[t] + 82


def reg_y(name: str) -> float:
    return REGS[1] + 64 + REG_ROWS.index(name) * 34


def col_x(f: float) -> float:
    """x of column position f (0..12, may be fractional), with gaps between slices."""
    s = min(int(f // 3), 3) if f < 12 else 3
    return AX0 + f * CELL + SGAP * s


def path_point(pts: list[tuple[float, float]], f: float) -> tuple[float, float]:
    lens = [((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 for (x1, y1), (x2, y2) in zip(pts, pts[1:])]
    d = clamp01(f) * sum(lens)
    for (p, q), L in zip(zip(pts, pts[1:]), lens):
        if d <= L or L == 0:
            k = d / L if L else 0
            return p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k
        d -= L
    return pts[-1]


# ---------------------------------------------------------------- frame state
class State:
    def __init__(self):
        self.scene_title = ""
        self.caption = ""
        self.o_arm = self.o_bus = self.o_pl = self.o_inner = 1.0
        self.lit = {"A": set(), "B": set()}
        self.regs = {"MODE": "–", "START": "0", "DONE": "0", "CYCLES": "0"}
        self.flash: dict[str, float] = {}
        self.packets: list[tuple] = []            # (tenant, label, x, y, alpha)
        self.run = None                           # dict: mode, cycle, tt, log
        self.results = 0.0
        self.pctrl = ["", ""]
        self.dyn_panel = 0.0
        self.title_card = 0.0
        self.summary = 0.0
        self.arm_note = ""
        self.b_net = "lenet"                      # what network B is: "lenet" or "mix"
        self.mix_card = 0.0


IMAGES = load_images()
IMG_SVG = {t: image_svg(IMAGES[t], 84, CARD_Y[t] + 64, 5) for t in "AB"}
# B's input in the layer mix is random test data, not a picture
IMG_SVG["mix"] = image_svg(np.random.default_rng(7).random((28, 28)) * 0.75, 84, CARD_Y["B"] + 64, 5)
# Model logs stretched to the measured end: the board for two LeNet-5s, RTL simulation for LeNet + mix.
RUNS = {"equal": schedule("equal", "lenet", TOTAL), "dynamic": schedule("dynamic", "lenet", TOTAL),
        "mix_dyn": schedule("dynamic", "mix", MIX_DYN)}
MIX_MOVES = sum(1 for i in range(1, len(RUNS["mix_dyn"]["log"]["A"]))
                if RUNS["mix_dyn"]["log"]["A"][i][2] != RUNS["mix_dyn"]["log"]["A"][i - 1][2]
                and RUNS["mix_dyn"]["log"]["A"][i][4] == "run")
WORK0 = sched.work_from(sched.LENET, 0)


def held(log, c: float):
    """(count, kind, layer) a tenant holds at cycle c, from its log."""
    for t0, t1, cnt, L, kind in log:
        if t0 <= c < t1:
            return cnt, kind, L
    return 0, "idle", None


def layer_progress(log, c: float) -> dict[str, float]:
    spans: dict[str, list[float]] = {}
    for t0, t1, _, L, _ in log:
        s = spans.setdefault(L, [t0, t1])
        s[0], s[1] = min(s[0], t0), max(s[1], t1)
    return {L: clamp01((c - a) / (b - a)) for L, (a, b) in spans.items()}


# ---------------------------------------------------------------- drawing
def draw_arm(st: State) -> str:
    x, y, w, h = ARM
    b = [rect(x, y, w, h, "#ffffff", stroke=INK, rx=16, sw=3),
         serif(x + 24, y + 46, "Arm Cortex-A9", 40, anchor="start"),
         text(x + 24, y + 72, "Zynq processing system · runs our C program", 20, MUTED, "start"),
         text(x + 24, y + 108, "DDR memory", 20, MUTED, "start", 600)]
    is_mix = st.b_net == "mix"
    for t, name in (("A", "Network A · LeNet-5"), ("B", "Network B · layer mix" if is_mix else "Network B · LeNet-5")):
        c, cl = COL[t]
        cy = CARD_Y[t]
        b.append(rect(64, cy, 512, CARD_H, cl, stroke=c, rx=12, sw=2))
        b.append(serif(84, cy + 42, name, 32, INK, "start"))
        b.append(IMG_SVG["mix" if is_mix and t == "B" else t])
        lines = (["input: random test data", "4 layers from our test suite:", "wide · tall · fc · deep",
                  "about 1/4 of LeNet's work"] if is_mix and t == "B" else
                ["input: a handwritten digit", "5 layers: conv1 conv2 fc1 fc2 fc3", "44 k INT8 weights",
                 "trained on MNIST, 98.5% accurate"])
        b.append(group([text(250, cy + 96 + 32 * i, s, 20, INK, "start") for i, s in enumerate(lines)] +
                       [text(320, cy + 280, st.arm_note, 22, MUTED, weight=600)], 1 - st.results))
        b.append(group(score_chart(t, cy), st.results))
    return group(b, st.o_arm)


def score_chart(t: str, cy: float) -> list[str]:
    c, _ = COL[t]
    s = SCORES[t]
    best = int(np.argmax(s))
    base, k = cy + 190, 1.15
    out = [text(250, cy + 82, "10 scores read back (INT8)", 20, MUTED, "start", 600),
           line(250, base, 560, base, N, 2)]
    for i, v in enumerate(s):
        bx = 254 + i * 30.5
        top, hh = (base - v * k, v * k) if v >= 0 else (base, -v * k)
        out.append(rect(bx, top, 24, hh, c if i == best else N, rx=3, sw=0))
        out.append(text(bx + 12, cy + 318, str(i), 18, INK if i == best else MUTED, weight=700 if i == best else 400))
    out.append(text(154, cy + 226, "prediction", 20, MUTED))
    out.append(serif(154, cy + 310, str(best), 80, c))
    return out


def draw_bus(st: State) -> str:
    x, y, w, h = BUS
    b = [rect(x, y, w, h, N_L, stroke=N, rx=10, sw=2),
         text(x + w / 2, y + h / 2, "AXI bus", 24, INK, weight=600,
              extra=f'transform="rotate(-90 {x + w / 2} {y + h / 2})"')]
    return group(b, st.o_bus)


def draw_pl(st: State) -> str:
    x, y, w, h = PL
    b = [rect(x, y, w, h, "#ffffff", stroke=INK, rx=16, sw=3),
         serif(x + 24, y + 46, "FPGA fabric · our TPU", 40, anchor="start"),
         text(x + 24, y + 72, "12 × 12 INT8 systolic array, 4 slices of 3 columns, 50 MHz", 20, MUTED, "start")]
    inner = []
    # registers
    rx_, ry, rw, rh = REGS
    inner.append(rect(rx_, ry, rw, rh, "#ffffff", stroke=INK, rx=10))
    inner.append(serif(rx_ + 16, ry + 33, "Registers", 30, anchor="start"))
    for name in REG_ROWS:
        yy = reg_y(name)
        f = st.flash.get(name, 0)
        inner.append(rect(rx_ + 8, yy - 24, rw - 16, 32, mix("#ffffff", "#ffe08a", f), rx=6, sw=0))
        inner.append(text(rx_ + 18, yy, name, 20, MUTED, "start"))
        inner.append(text(rx_ + rw - 18, yy, st.regs[name], 20, INK, "end", 600))
    # buffers
    for t in "AB":
        c, cl = COL[t]
        by = BUF_Y[t]
        inner.append(rect(744, by, 262, BUF_H, "#ffffff", stroke=c, rx=10))
        inner.append(serif(760, by + 36, f"Buffers {t}", 30, c, "start"))
        for name in CHIPS:
            cx, cyy = chip_xy(t, name)
            on = name in st.lit[t]
            inner.append(rect(cx - 26, cyy - 22, 52, 44, c if on else cl, stroke=c, rx=6, sw=2))
            inner.append(text(cx, cyy + 7, name, 18 if name != "bias" else 16, "#ffffff" if on else c, weight=600))
        inner.append(text(760, by + 150, "on-chip memory (BRAM)", 18, MUTED, "start"))
        inner.append(text(760, by + 176, "W weights · X inputs · Y outputs", 16, MUTED, "start"))
    # part_ctrl
    px, py, pw, ph = PCTRL
    inner.append(rect(px, py, pw, ph, N_L, stroke=N, rx=10))
    inner.append(serif(px + 18, py + 34, "part_ctrl  ·  decides which network gets which slices", 30, anchor="start"))
    inner.append(text(px + 18, py + 66, st.pctrl[0], 20, INK, "start"))
    inner.append(text(px + 18, py + 94, st.pctrl[1], 20, MUTED, "start"))
    if st.dyn_panel > 0 and st.run:
        inner.append(group(work_panel(st), st.dyn_panel))
    inner += draw_array(st)
    inner += draw_progress(st)
    inner += draw_gantt(st)
    b.append(group(inner, st.o_inner))
    return group(b, st.o_pl)


def work_panel(st: State) -> list[str]:
    px, py, pw, ph = PCTRL
    out = []
    for i, t in enumerate("AB"):
        c, cl = COL[t]
        run = RUNS[st.run["key"]]
        prog = layer_progress(run["log"][t], st.run["cycle"])
        li = sum(1 for n in run["layers"][t] if prog.get(n, 0) >= 1)
        wk = run["work"][t][li]
        yy = py + 50 + i * 30
        out.append(text(px + 604, yy + 16, f"work left {t}", 16, MUTED, "end"))
        out.append(rect(px + 612, yy, 130, 20, cl, rx=4, sw=0))
        out.append(rect(px + 612, yy, 130 * wk / WORK0, 20, c, rx=4, sw=0))
        out.append(text(px + 750, yy + 16, f"{wk:,}", 16, INK, "start"))
    return out


def draw_array(st: State) -> list[str]:
    out = []
    run = st.run
    ca = cb = 0
    kind_a = kind_b = "idle"
    if run:
        ca, kind_a, _ = held(RUNS[run["key"]]["log"]["A"], run["cycle"])
        cb, kind_b, _ = held(RUNS[run["key"]]["log"]["B"], run["cycle"])
    owner = ["A" if s < ca else ("B" if s >= 4 - cb else "N") for s in range(4)]
    for s in range(4):
        out.append(text(col_x(s * 3 + 1.5), AY0 - 12, f"slice {s}", 16, MUTED))
    for r in range(12):
        for cidx in range(12):
            o = owner[cidx // 3]
            cl = IDLE if o == "N" else COL[o][1]
            out.append(rect(col_x(cidx) + 1.5, AY0 + r * CELL + 1.5, CELL - 3, CELL - 3, cl, rx=3, sw=0))
    # moving X values: each row enters one cycle after the row above (skew), so a diagonal wavefront
    if run and run.get("live", True):
        for t, cnt, kind, first in (("A", ca, kind_a, 0), ("B", cb, kind_b, 12 - 3 * cb)):
            if not cnt or kind != "run":
                continue
            c, _ = COL[t]
            width = cnt * 3
            for r in range(12):
                p = (run["tt"] * 4.0 - r * 0.5) % 2.0
                while p < width - 0.5:
                    cx = col_x(first + p) + CELL / 2
                    out.append(f'<circle cx="{cx:.1f}" cy="{AY0 + r * CELL + CELL / 2:.1f}" r="6" fill="{c}"/>')
                    p += 2.0
    # feeds
    a_on = 1.0 if (run and ca) else 0.35
    out.append(line(1006, BUF_Y["A"] + 100, AX0 - 8, AY0 + 180, A, 4, a_on, head=True))
    out.append(text(AX0 - 52, AY0 + 150, "feed A", 16, A, weight=600, opacity=a_on))
    if run and cb:
        first = 12 - 3 * cb
        mx = col_x(first) - SGAP / 2
        out.append(rect(mx - 4, AY0 - 2, 8, 12 * CELL + 4, INK, rx=3, sw=0))
        yb = AY0 + 12 * CELL + 40
        out.append(f'<polyline points="1006,{BUF_Y["B"] + 100} 1060,{BUF_Y["B"] + 100} 1060,{yb} {mx:.1f},{yb} '
                   f'{mx:.1f},{AY0 + 12 * CELL + 10}" fill="none" stroke="{B}" stroke-width="4" '
                   f'marker-end="url(#ah-{B[1:]})"/>')
        out.append(text(1072, yb - 10, "feed B", 16, B, "start", 600))
    else:
        yb = AY0 + 12 * CELL + 40
        out.append(f'<polyline points="1006,{BUF_Y["B"] + 100} 1060,{BUF_Y["B"] + 100} 1060,{yb}" fill="none" '
                   f'stroke="{B}" stroke-width="4" opacity="0.35"/>')
    return out


def draw_progress(st: State) -> list[str]:
    x0, y0 = 1540, 352
    out = [serif(x0, y0 + 6, "Layers done", 28, anchor="start")]
    for i, t in enumerate("AB"):
        names = [L.name for L in (sched.LENET if t == "A" else NETS[st.b_net])]
        c, cl = COL[t]
        yy = y0 + 30 + i * 86
        out.append(text(x0, yy + 24, f"Network {t}", 18, c, "start", 600))
        prog = layer_progress(RUNS[st.run["key"]]["log"][t], st.run["cycle"]) if st.run else {}
        for j, n in enumerate(names):
            bx = x0 + j * 62
            f = prog.get(n, 0)
            done = f >= 1
            out.append(rect(bx, yy + 34, 56, 34, c if done else cl, rx=5, sw=0))
            if 0 < f < 1:
                out.append(rect(bx, yy + 62, 56 * f, 6, c, rx=2, sw=0))
            out.append(text(bx + 28, yy + 56, n, 15, "#ffffff" if done else c, weight=600))
    cyc = st.run["cycle"] if st.run else 0
    out.append(text(x0, y0 + 220, "Cycle", 20, MUTED, "start"))
    out.append(serif(x0, y0 + 296, f"{int(round(cyc)):,}", 76, INK, "start"))
    out.append(text(x0, y0 + 322, f"= {cyc / CLOCK_MHZ:,.0f} µs at 50 MHz", 18, MUTED, "start"))
    return out


def draw_gantt(st: State) -> list[str]:
    gx, gy, gw = GANTT
    out = [text(gx, gy - 12, "Who owns each slice over time", 18, MUTED, "start", 600)]
    for s in range(4):
        out.append(rect(gx, gy + s * 26, gw, 20, N_L, rx=3, sw=0))
        out.append(text(gx - 10, gy + s * 26 + 15, f"{s}", 14, MUTED, "end"))
    if st.run:
        run = RUNS[st.run["key"]]
        out += gantt_bars(run, gx, gy, gw, run["total"], st.run["cycle"])
    return out


def gantt_bars(run: dict, gx: float, gy: float, gw: float, axis: float, upto: float) -> list[str]:
    """Slice ownership up to cycle upto: A fills slices from 0 up, B from 3 down; drains in the light tint."""
    out = []
    for t in "AB":
        c, cl = COL[t]
        for t0, t1, cnt, _, kind in run["log"][t]:
            if t0 >= upto:
                continue
            x1, x2 = gx + gw * t0 / axis, gx + gw * min(t1, upto) / axis
            for s in (range(cnt) if t == "A" else range(4 - cnt, 4)):
                out.append(rect(x1, gy + s * 26, x2 - x1 + 0.6, 20, c if kind == "run" else cl, rx=0, sw=0))
    return out


def draw_packets(st: State) -> str:
    out = []
    for t, label, x, y, a in st.packets:
        c, _ = COL.get(t, (INK, N_L))
        w = 30 + 11 * len(label)
        out.append(group([rect(x - w / 2, y - 18, w, 36, c, stroke="#ffffff", rx=8, sw=2),
                          text(x, y + 7, label, 18, "#ffffff", weight=700)], a))
    return "".join(out)


def frame_svg(st: State) -> str:
    marks = "".join(f'<marker id="ah-{c[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" '
                    f'markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                    for c in (INK, A, B, N))
    body = [f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
            serif(40, 76, st.scene_title, 46, INK, "start"),
            serif(W - 40, 76, "ChiliTPU", 36, MUTED, "end", italic=True),
            draw_arm(st), draw_bus(st), draw_pl(st), draw_packets(st),
            serif(W / 2, 1030, st.caption, 36, INK)]
    if st.title_card > 0:
        body.append(group([rect(0, 0, W, H, SURFACE, rx=0, sw=0),
                           serif(W / 2, 440, "ChiliTPU", 150, INK),
                           serif(W / 2, 520, "Two neural networks sharing one systolic array", 52, INK, italic=True),
                           text(W / 2, 570, "Zybo Z7-20 · Arm Cortex-A9 + our 12 × 12 INT8 TPU in the FPGA", 26, MUTED),
                           rect(W / 2 - 200, 620, 180, 10, A, rx=5, sw=0),
                           rect(W / 2 + 20, 620, 180, 10, B, rx=5, sw=0)], st.title_card))
    if st.mix_card > 0:
        body.append(group(mix_card(), st.mix_card))
    if st.summary > 0:
        body.append(group(summary_card(), st.summary))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="{FONT}"><defs>{marks}</defs>' + "".join(body) + "</svg>")


def summary_card() -> list[str]:
    out = [rect(0, 0, W, H, SURFACE, rx=0, sw=0),
           serif(W / 2, 150, "Same answers, same time", 80, INK),
           text(W / 2, 205, "Verified on the Zybo Z7-20 (Zynq-7020) board: two LeNet-5s from START to DONE", 26, MUTED)]
    rows = [("Mode 1 · equal split", TOTAL, A), ("Mode 2 · dynamic split", TOTAL, A),
            ("Paper's shared feed (same board)", PAPER, N)]
    x0, bw = 760, 640
    for i, (name, v, c) in enumerate(rows):
        y = 290 + i * 110
        out.append(serif(x0 - 30, y + 44, name, 38, INK, "end"))
        out.append(rect(x0, y, bw * v / PAPER, 64, c, rx=6, sw=0))
        out.append(text(x0 + bw * v / PAPER + 16, y + 44, f"{v:,} cycles  ({v / CLOCK_MHZ:,.0f} µs)", 28, INK, "start", 600))
    out += [serif(W / 2, 694, "Both networks predict correctly: 7 and 2.", 44, INK),
            text(W / 2, 750, "Two copies of LeNet-5 always have the same work left, so dynamic mode picks 2 + 2, like equal mode.", 26, INK),
            text(W / 2, 790, "It moves the split only when one network has more than twice the other's work left.", 26, INK),
            text(W / 2, 850, f"Our design is {PAPER / TOTAL:.2f}× faster than the paper's: each half has its own feed, and weights load during compute.", 26, INK),
            text(W / 2, 960, "Scores: bit-exact INT8 model (the board matches it bit for bit). Cycle totals: board measurements; "
                 "layer timing inside the animation is approximate.", 18, MUTED),
            serif(W / 2, 1036, REPO_URL, 34, INK)]
    return out


def mix_card() -> list[str]:
    out = [rect(0, 0, W, H, SURFACE, rx=0, sw=0),
           serif(W / 2, 150, "Uneven work: the split follows it", 80, INK),
           text(W / 2, 205, "LeNet-5 + layer mix, from START to DONE · verified on the Zybo Z7-20 (Zynq-7020) board", 26, MUTED)]
    rows = [("Mode 1 · equal split", MIX_EQUAL, A), ("Mode 2 · dynamic split", MIX_DYN, A),
            ("Paper's shared feed (same design)", MIX_PAPER, N)]
    x0, bw = 760, 640
    for i, (name, v, c) in enumerate(rows):
        y = 290 + i * 110
        out.append(serif(x0 - 30, y + 44, name, 38, INK, "end"))
        out.append(rect(x0, y, bw * v / MIX_PAPER, 64, c, rx=6, sw=0))
        out.append(text(x0 + bw * v / MIX_PAPER + 16, y + 44, f"{v:,} cycles  ({v / CLOCK_MHZ:,.0f} µs)", 28, INK, "start", 600))
    out += [serif(W / 2, 694, f"Mode 2 changed the split {MIX_MOVES} times, and gave A every slice once B was done.", 44, INK),
            text(W / 2, 750, "Each change first drains the slices it hands over, so on this pair it ends "
                 f"{(MIX_DYN / MIX_EQUAL - 1) * 100:.0f}% behind the equal split.", 26, INK),
            text(W / 2, 790, "Both of our modes beat the paper's shared feed: one feed per network matters more than the split rule.", 26, INK),
            text(W / 2, 960, "Cycle totals: results/m4.md. Split timing inside the animation: our schedule model, "
                 "stretched to that total.", 18, MUTED)]
    return out


# ---------------------------------------------------------------- timeline
LOAD_ITEMS = [("A", "W"), ("A", "X"), ("A", "bias"), ("B", "W"), ("B", "X"), ("B", "bias")]
SCENES = [("title", 4.0), ("intro", 7.0), ("load", 9.0), ("run1", 14.0), ("result1", 7.0),
          ("switch", 4.5), ("run2", 11.0), ("result2", 4.5),
          ("swap", 6.0), ("run3", 26.0), ("mixcard", 10.0), ("summary", 9.0)]
# What part_ctrl is doing in the LeNet + mix run, one line per change of A's slice count (from the
# model's trace: conv1 has 6 outputs; A > 2xB; conv2's last tile is 1 slice wide; within 2x; A > 2xB; B done).
MIX_REASONS = ["LeNet's conv1 has only 6 outputs, so A can use 2 slices. B gets the other 2.",
               "A has more than twice B's work left: 3 slices for A, 1 for B.",
               "A's last conv2 tile needs only 1 slice, so the 3 spare slices go to B.",
               "Their work left is within 2× of each other: back to 2 + 2.",
               "A has more than twice B's work left again: 3 + 1.",
               "B is done, so A gets every slice it can use."]
MIX_SEGMENTS = [t0 for i, (t0, _, cnt, _, kind) in enumerate(RUNS["mix_dyn"]["log"]["A"])
                if kind == "run" and (i == 0 or cnt != RUNS["mix_dyn"]["log"]["A"][i - 1][2])]


def mix_reason(c: float) -> str:
    i = sum(1 for t0 in MIX_SEGMENTS if t0 <= c) - 1
    return MIX_REASONS[min(max(i, 0), len(MIX_REASONS) - 1)]


def scene_at(t: float) -> tuple[str, float, float]:
    t0 = 0.0
    for name, d in SCENES:
        if t < t0 + d:
            return name, t - t0, d
        t0 += d
    return SCENES[-1][0], SCENES[-1][1], SCENES[-1][1]


def card_point(t: str) -> tuple[float, float]:
    return 576, CARD_Y[t] + CARD_H / 2


def to_buffer(t: str, chip: str, f: float):
    sx, sy = card_point(t)
    cx, cy = chip_xy(t, chip)
    return path_point([(sx, sy), (660, sy), (660, cy), (cx, cy)], ease(f))


def from_buffer(t: str, f: float):
    sx, sy = card_point(t)
    cx, cy = chip_xy(t, "Y")
    return path_point([(cx, cy), (660, cy), (660, sy), (sx, sy)], ease(f))


def to_reg(name: str, f: float):
    yy = reg_y(name) - 8
    return path_point([(560, 200), (660, 200), (660, yy), (870, yy)], ease(f))


def build_state(t: float) -> State:
    st = State()
    name, lt, d = scene_at(t)
    all_lit = {"A": {"W", "X", "bias"}, "B": {"W", "X", "bias"}}
    if name == "title":                         # the diagram stays hidden; the intro fades it in
        st.o_arm = st.o_bus = st.o_pl = 0.0
        st.title_card = 1 - ease(seg(lt, 3.2, 4.0))
        return st
    if name == "intro":
        st.scene_title = "The system"
        st.o_arm, st.o_bus, st.o_pl = ease(seg(lt, 0, 1.2)), ease(seg(lt, 1.0, 2.0)), ease(seg(lt, 1.6, 2.8))
        st.o_inner = ease(seg(lt, 2.6, 3.8))
        st.caption = ("The Arm core holds two trained networks and one image each."
                      if lt < 3.5 else "Our TPU sits in the FPGA, on the same chip, connected over the AXI bus.")
        st.pctrl = ["Waiting for work", ""]
        return st
    if name == "load":
        st.scene_title = "1 · Arm loads the TPU"
        st.arm_note = "sending to the TPU →" if lt < 5.4 else ""
        st.pctrl = ["Waiting for START", ""]
        for i, (tn, chip) in enumerate(LOAD_ITEMS):
            a0 = 0.3 + i * 0.75
            f = seg(lt, a0, a0 + 1.1)
            if 0 < f < 1:
                x, y = to_buffer(tn, chip, f)
                st.packets.append((tn, chip, x, y, 1.0))
            if f >= 1:
                st.lit[tn].add(chip)
        for reg, val, a0 in (("MODE", "1  (equal)", 5.6), ("START", "1", 7.3)):
            f = seg(lt, a0, a0 + 1.0)
            if 0 < f < 1:
                x, y = to_reg(reg, f)
                st.packets.append(("N", f"{reg} = {val.split()[0]}", x, y, 1.0))
            if f >= 1:
                st.regs[reg] = val
                st.flash[reg] = 1 - seg(lt, a0 + 1.0, a0 + 1.8)
        st.caption = ("Over the bus, the Arm writes each network's weights, input image and bias into the TPU's buffers."
                      if lt < 5.4 else "Then it picks the split mode and writes START.")
        if lt > 7.4:
            st.pctrl = ["Mode 1 · equal: 2 slices for A, 2 slices for B", "A network never gets more slices than it can use."]
        return st
    if name in ("run1", "run2"):
        mode = "equal" if name == "run1" else "dynamic"
        st.arm_note = "waiting for DONE …"
        st.lit = {k: set(v) for k, v in all_lit.items()}
        st.regs.update(MODE="1  (equal)" if mode == "equal" else "2  (dynamic)", START="1")
        run_d = d - 1.5
        frac = seg(lt, 0.3, 0.3 + run_d)
        cyc = TOTAL * frac
        st.run = {"key": mode, "cycle": cyc, "tt": lt, "live": frac < 1}
        st.regs["CYCLES"] = f"{int(round(cyc)):,}"
        if frac >= 1:
            st.regs["DONE"] = "1"
            st.flash["DONE"] = 1 - seg(lt, 0.3 + run_d, 0.3 + run_d + 0.8)
        if mode == "equal":
            st.scene_title = "2 · Both networks run at once · Mode 1 (equal split)"
            st.pctrl = ["Mode 1 · equal: 2 slices for A, 2 slices for B", "A network never gets more slices than it can use."]
            st.caption = ("Each network streams its data through its own half of the array, from its own feed."
                          if frac < 0.45 else "Each output tile, the next weights load in the background, so the array never stops to load.")
        else:
            st.scene_title = "4 · Run again · Mode 2 (dynamic split)"
            st.pctrl = ["Mode 2 · dynamic: split by the work each has left",
                        "A > 2×B → 3+1 · B > 2×A → 1+3 · else 2+2"]
            st.dyn_panel = 1.0
            st.caption = ("part_ctrl compares the work each network has left, at every output tile."
                          if frac < 0.5 else "Two identical networks always have equal work left, so it keeps the 2 + 2 split.")
        if frac >= 1:
            st.caption = "DONE: both networks finished at the same cycle."
        return st
    if name in ("result1", "result2"):
        mode = "equal" if name == "result1" else "dynamic"
        st.scene_title = "3 · Results go back to the Arm" if name == "result1" else "5 · Same results"
        st.lit = {k: set(v) | {"Y"} for k, v in all_lit.items()}
        st.regs.update(MODE="1  (equal)" if mode == "equal" else "2  (dynamic)", START="1", DONE="1",
                       CYCLES=f"{TOTAL:,}")
        st.run = {"key": mode, "cycle": TOTAL, "tt": 0, "live": False}
        st.pctrl = ["Done", ""]
        span = 1.6 if name == "result1" else 1.0
        for tn in "AB":
            f = seg(lt, 0.4, 0.4 + span)
            if 0 < f < 1:
                x, y = from_buffer(tn, f)
                st.packets.append((tn, "Y: 10 scores", x, y, 1.0))
        st.results = ease(seg(lt, 0.4 + span, 0.9 + span))
        st.caption = ("The Arm reads each network's 10 output scores back over the bus and picks the largest."
                      if lt < 3.4 else "Network A says 7, network B says 2. Both correct.")
        if name == "result2":
            st.caption = "Same predictions: 7 and 2, in the same number of cycles."
        return st
    if name == "switch":
        st.scene_title = "Change one register"
        st.lit = {k: set(v) for k, v in all_lit.items()}
        st.regs.update(MODE="1  (equal)", START="0", DONE="0", CYCLES="0")
        st.results = 1 - ease(seg(lt, 0.0, 0.8))
        st.pctrl = ["Waiting for START", ""]
        for reg, val, a0 in (("MODE", "2  (dynamic)", 1.0), ("START", "1", 2.8)):
            f = seg(lt, a0, a0 + 1.0)
            if 0 < f < 1:
                x, y = to_reg(reg, f)
                st.packets.append(("N", f"{reg} = {val.split()[0]}", x, y, 1.0))
            if f >= 1:
                st.regs[reg] = val
                st.flash[reg] = 1 - seg(lt, a0 + 1.0, a0 + 1.6)
        st.caption = "The weights and images are still in the buffers. The Arm only changes MODE to 2 and starts again."
        return st
    if name == "swap":
        st.scene_title = "6 · A second network with less work"
        st.b_net = "mix"
        st.lit = {"A": {"W", "X", "bias"}, "B": set()}
        st.regs.update(MODE="2  (dynamic)", START="0", DONE="0", CYCLES="0")
        st.pctrl = ["Waiting for START", ""]
        st.arm_note = "sending to the TPU →"
        for i, chip in enumerate(("W", "X", "bias")):
            a0 = 0.6 + i * 0.75
            f = seg(lt, a0, a0 + 1.1)
            if 0 < f < 1:
                x, y = to_buffer("B", chip, f)
                st.packets.append(("B", chip, x, y, 1.0))
            if f >= 1:
                st.lit["B"].add(chip)
        f = seg(lt, 4.2, 5.2)
        if 0 < f < 1:
            x, y = to_reg("START", f)
            st.packets.append(("N", "START = 1", x, y, 1.0))
        if f >= 1:
            st.regs["START"] = "1"
            st.flash["START"] = 1 - seg(lt, 5.2, 5.9)
        st.caption = ("Network B is now a mix of 4 test layers, with about a quarter of LeNet's work."
                      if lt < 3.2 else "The Arm loads B's buffers and starts again in Mode 2.")
        return st
    if name == "run3":
        st.scene_title = "7 · Mode 2 (dynamic split) with uneven work"
        st.b_net = "mix"
        st.arm_note = "waiting for DONE …"
        st.lit = {k: set(v) for k, v in all_lit.items()}
        st.regs.update(MODE="2  (dynamic)", START="1")
        run_d = d - 1.5
        frac = seg(lt, 0.3, 0.3 + run_d)
        cyc = MIX_DYN * frac
        st.run = {"key": "mix_dyn", "cycle": cyc, "tt": lt, "live": frac < 1}
        st.regs["CYCLES"] = f"{int(round(cyc)):,}"
        ca = held(RUNS["mix_dyn"]["log"]["A"], cyc)[0]
        cb = held(RUNS["mix_dyn"]["log"]["B"], cyc)[0]
        st.pctrl = [f"Now: {ca} slice{'s' if ca != 1 else ''} for A, {cb} for B",
                    "A > 2×B → 3+1 · B > 2×A → 1+3 · else 2+2"]
        st.dyn_panel = 1.0
        st.caption = mix_reason(cyc)
        if frac >= 1:
            st.regs["DONE"] = "1"
            st.flash["DONE"] = 1 - seg(lt, 0.3 + run_d, 0.3 + run_d + 0.8)
            st.caption = "DONE: B finished first, and its slices went to A."
        return st
    if name == "mixcard":                       # fade in over the end of the uneven run
        st = build_state(sum(d for n, d in SCENES if n not in ("mixcard", "summary")) - 0.01)
        st.mix_card = ease(seg(lt, 0.0, 0.8))
        return st
    if name == "summary":                       # fade in over the last frame of the run before
        st = build_state(sum(d for _, d in SCENES[:-1]) - 0.01)
        st.summary = ease(seg(lt, 0.0, 0.8))
        return st
    return st


# ---------------------------------------------------------------- html
def write_html(out: Path) -> None:
    """Fill scripts/tpu_video_template.html with this file's data: the same animation, live in a browser."""
    import json
    data = {"colors": {"A": A, "A_L": A_L, "B": B, "B_L": B_L},
            "repo_url": REPO_URL, "total": TOTAL, "paper": PAPER, "clock_mhz": CLOCK_MHZ, "scores": SCORES, "work0": WORK0,
            "mix": {"equal": MIX_EQUAL, "dyn": MIX_DYN, "paper": MIX_PAPER, "moves": MIX_MOVES,
                    "reasons": MIX_REASONS, "segments": [round(x, 1) for x in MIX_SEGMENTS]},
            "nets": {k: [L.name for L in v] for k, v in NETS.items()},
            "images": {t: [round(float(v), 2) for v in IMAGES[t].ravel()] for t in "AB"},
            "mix_image": [round(float(v), 2) for v in np.random.default_rng(7).random((28, 28)).ravel() * 0.75],
            "runs": {k: {"total": r["total"], "layers": r["layers"], "work": r["work"],
                         "log": {t: [[round(t0, 1), round(t1, 1), c, L, kd] for t0, t1, c, L, kd in r["log"][t]]
                                 for t in "AB"}} for k, r in RUNS.items()}}
    tpl = (Path(__file__).resolve().parent / "tpu_video_template.html").read_text()
    out.write_text(tpl.replace("__DATA__", json.dumps(data, separators=(",", ":"))))


# ---------------------------------------------------------------- render
def render_frame(i: int, tmp: Path, rsvg: str) -> None:
    svg = tmp / f"f{i:05d}.svg"
    svg.write_text(frame_svg(build_state(i / FPS)))
    subprocess.run([rsvg, "-o", str(tmp / f"f{i:05d}.png"), str(svg)], check=True)
    svg.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--still", type=float, help="write one PNG at this time (s) next to the video")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--html", action="store_true", help="write the browser version next to the video instead")
    args = ap.parse_args()
    if args.html:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        page = args.out.with_suffix(".html")
        write_html(page)
        print(f"tpu_video.py: wrote {page.relative_to(REPO)}")
        return 0
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        print("tpu_video.py: needs rsvg-convert (brew install librsvg)", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        p = args.out.with_name(f"still_{args.still:05.1f}.png")
        svg = p.with_suffix(".svg")
        svg.write_text(frame_svg(build_state(args.still)))
        subprocess.run([rsvg, "-o", str(p), str(svg)], check=True)
        svg.unlink()
        print(p)
        return 0
    n = int(sum(d for _, d in SCENES) * FPS)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda i: render_frame(i, tmp, rsvg), range(n)))
        swift = Path(__file__).resolve().parent / "frames_to_mp4.swift"
        subprocess.run(["swift", str(swift), str(tmp), str(FPS), str(args.out)], check=True)
        # a 720p copy under GitHub's 10 MB upload limit, so it can play inline in the README
        small = args.out.with_name(args.out.stem + "_720p.mp4")
        subprocess.run(["swift", str(swift), str(tmp), str(FPS), str(small), "1280", "720", "600000"], check=True)
    print(f"tpu_video.py: wrote {n} frames ({n / FPS:.0f} s) to {args.out.relative_to(REPO)} and {small.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
