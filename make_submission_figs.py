# -*- coding: utf-8 -*-
"""Generate submission figures at 300 dpi for Applied Sciences.
1. fig2_calibration.png  - replotted from perception/calibration_curves.csv (no inference)
2. fig3_single_types.png - assemble the five fig_A_*.png panels into one figure
3. fig1_framework.png    - benchmark framework schematic
"""
import csv, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))          # degradation_benchmark_20261201
RES = os.path.join(ROOT, "results")
PER = os.path.join(ROOT, "perception")
OUT = os.path.join(ROOT, "submission_figs")
os.makedirs(OUT, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

GRAY = "#444444"

# ---------------------------------------------------------------- fig 2: calibration curves
rows = list(csv.DictReader(open(os.path.join(PER, "calibration_curves.csv"), encoding="utf-8")))
sub = [r for r in rows if r["model"] == "improved" and r["split"] == "test"]
OPS = {"brightness": "Brightness reduction", "overexposure": "Overexposure",
       "gamma": "Gamma darkening", "contrast": "Contrast reduction",
       "blur": "Gaussian blur", "occlusion": "Soil-coloured occlusion"}
MARK = dict(zip(OPS, "os^Dv>"))
COL = dict(zip(OPS, plt.cm.tab10.colors))

fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
keys = [("iou", "Pixel IoU"), ("loose_miss_rate", "Missed-detection rate"),
        ("false_alarm", "False-detection rate")]
clean = next(r for r in sub if r["operator"] == "clean")
for op in OPS:
    cs = sorted([r for r in sub if r["operator"] == op], key=lambda r: int(r["level"]))
    xs = [0] + [int(r["level"]) for r in cs]
    for ax, (k, ylab) in zip(axes, keys):
        ys = [float(clean[k])] + [float(r[k]) for r in cs]
        sd = [0.0] + [float(r.get(k + "_sd") or 0) for r in cs]
        ax.errorbar(xs, ys, yerr=sd, marker=MARK[op], ms=4, lw=1.2, capsize=2,
                    color=COL[op], label=OPS[op])
for ax, (k, ylab) in zip(axes, keys):
    ax.set_xlabel("Operator intensity level (0 = clean)")
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylim(0, 0.4)
axes[1].set_ylim(0, 1.0)
axes[2].set_ylim(0, 0.6)
axes[1].legend(fontsize=7, ncol=2, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_calibration.png"), dpi=300)
plt.close(fig)
print("wrote fig2_calibration.png")

# ---------------------------------------------------------------- fig 3: assemble five panels
from PIL import Image
panels = ["noise", "phantom", "miss", "delay", "velbias"]
titles = {"noise": "(a) Position error", "phantom": "(b) False detection",
          "miss": "(c) Missed detection", "delay": "(d) Observation latency",
          "velbias": "(e) Heading-estimation error"}
imgs = [Image.open(os.path.join(RES, "fig_A_%s.png" % p)) for p in panels]
w, h = imgs[0].size
scale = 0.62
tw, th = int(w * scale), int(h * scale)
canvas = Image.new("RGB", (tw * 3 + 40, th * 2 + 30), "white")
pos = [(0, 0), (tw + 20, 0), (2 * (tw + 20), 0), (0, th + 10), (tw + 20, th + 10)]
for im, (x, y) in zip(imgs, pos):
    canvas.paste(im.resize((tw, th)), (x, y))
canvas.save(os.path.join(OUT, "fig3_single_types.png"), dpi=(300, 300))
print("wrote fig3_single_types.png")

# ---------------------------------------------------------------- fig 1: framework schematic
fig, ax = plt.subplots(figsize=(10.5, 4.8))
ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.8); ax.axis("off")

def box(x, y, w, h, text, fc="#eef3fa", ec=GRAY, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2, style="-|>", color=GRAY, lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, color=color, lw=lw, linestyle=ls))

# top pipeline
box(0.3, 3.0, 2.2, 1.3, "Field tasks\n(moving regions)", fc="#f5f5f5")
box(3.0, 3.0, 2.3, 1.3, "Perception\nfield recognition model\n(YOLOv8 segmentation)", fc="#e8f2e8")
box(5.8, 3.0, 2.1, 1.3, "Communication\npacket loss", fc="#f5f5f5")
box(8.3, 3.0, 1.9, 1.3, "Decision rule\nLP-PFG\n(potential game)", fc="#fdeecd")
arrow(2.5, 3.65, 3.0, 3.65); arrow(5.3, 3.65, 5.8, 3.65); arrow(7.9, 3.65, 8.3, 3.65)

# decision -> motion, motion -> world-state feedback (routed above the degradation box)
box(8.3, 1.4, 1.9, 1.1, "Motion\nkinematic model", fc="#f5f5f5")
arrow(9.25, 3.0, 9.25, 2.5)
arrow(8.3, 1.95, 1.4, 1.95, ls="--", lw=1.3)
arrow(1.4, 1.95, 1.4, 3.0, ls="--", lw=1.3)
ax.text(4.85, 2.16, "world state", fontsize=8.5, color=GRAY, ha="center")

# degradation injection (bottom centre) and its dashed influence arrows
box(3.0, 0.3, 4.9, 1.1,
    "Degradation injection (this benchmark)\nposition error - latency - heading error\nmissed detection - false detection",
    fc="#fbe4e4", fs=9)
ax.text(5.45, 2.62, "alters only the information read by the decision rule",
        fontsize=8.5, color="#a33", ha="center")
arrow(4.1, 1.4, 4.1, 3.0, color="#a33", ls="--")
arrow(6.9, 1.4, 8.9, 3.0, color="#a33", ls="--")

# measurement (bottom left)
box(0.3, 0.3, 2.2, 1.1, "Measurement\ndecision layer:\npotential gap, realised regret",
    fc="#e8e8f7", fs=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_framework.png"), dpi=300)
plt.close(fig)
print("wrote fig1_framework.png")
