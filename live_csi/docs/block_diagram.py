"""Draws block_diagram.png: the live CSI pipeline."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BG, BOX, EDGE, TXT, SUB = "#191919", "#232323", "#3a3a3a", "#efefef", "#9c9c9c"
BLUE, ORANGE, GREEN = "#338ced", "#e76624", "#0aac23"

fig = plt.figure(figsize=(16, 9.6), facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 96); ax.axis("off")


def box(x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=BOX, ec=color, lw=1.8))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", color=TXT, fontsize=11.5, weight="bold")
    ax.text(x + w / 2, y + h - 6.6, "\n".join(lines), ha="center", va="top", color=SUB, fontsize=9.2,
            linespacing=1.45)


def arrow(x0, y0, x1, y1, label=None, color=SUB, dy=1.3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, color=color, lw=1.6,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="bottom", color=SUB, fontsize=8.5)


ax.text(4, 92, "Live channel state (\"CSI\") from an LTE tower with one Airspy Mini", color=TXT, fontsize=16, weight="bold")
ax.text(4, 88.3, "Stage 1 radio  ·  Stage 2 find the LTE structure  ·  Stage 3 estimate the channel  ·  Stage 4 decide 'is someone moving?'  ·  Stage 5 show it",
        color=SUB, fontsize=10)

# row 1: radio
y1, h1 = 64, 19
box(3, y1, 26, h1, "LTE tower (cell 388)", ["765.5 MHz, 15 MHz wide", "sends known pilots", "on fixed subcarriers"], SUB)
box(38, y1, 26, h1, "Room + you", ["direct path + reflections", "(walls, furniture, body)", "body moves -> channel changes"], ORANGE)
box(73, y1, 26, h1, "Airspy Mini", ["tuned 765.4 MHz", "6 M samples/s, 6 MHz slice", "streams to a ring buffer"], SUB)
box(108, y1, 48, h1, "Every 50 ms: grab newest 12 ms", ["72,000 samples  (20 snapshots per second)",
                                                        "shift +100 kHz to the LTE centre",
                                                        "resample 6 -> 7.68 MS/s (LTE's native rate)"], BLUE)
arrow(29, y1 + h1 / 2, 38, y1 + h1 / 2, "radio wave")
arrow(64, y1 + h1 / 2, 73, y1 + h1 / 2)
arrow(99, y1 + h1 / 2, 108, y1 + h1 / 2)

# row 2: sync + estimation
y2, h2 = 34, 22
box(3, y2, 34, h2, "Sync to the cell", ["CFO: cyclic-prefix correlation", "(Airspy is ~1.3 kHz off)",
                                         "PSS search -> 5 ms frame timing", "slot 0 vs slot 10: pick the",
                                         "hypothesis with smooth pilots"], BLUE)
box(43, y2, 34, h2, "OFDM demodulate", ["FFT (512) of the 2 pilot-bearing", "symbols in each 0.5 ms slot",
                                         "-> ~46 symbols per snapshot", "keep port-0 pilot subcarriers",
                                         "(every 3rd subcarrier, 45 kHz)"], BLUE)
box(83, y2, 36, h2, "Channel estimate  H = Y / X", ["Y = what we received on a pilot", "X = the pilot the tower sent",
                                                     "H = gain+phase of the air path", "align phase, average ~23 symbols",
                                                     "-> |H| at ~110 pilot frequencies"], GREEN)
box(125, y2, 31, h2, "Group into 55 channels", ["6 subcarriers = 90 kHz each", "763.0 ... 768.0 MHz",
                                                 "amplitude per channel", "= one 'CSI vector'", "(55 numbers, 20x/s)"], GREEN)
arrow(132, y1, 20, y2 + h2, None)
arrow(37, y2 + h2 / 2, 43, y2 + h2 / 2)
arrow(77, y2 + h2 / 2, 83, y2 + h2 / 2)
arrow(119, y2 + h2 / 2, 125, y2 + h2 / 2)

# row 3: motion + display
y3, h3 = 5, 22
box(3, y3, 40, h3, "Per-channel fluctuation (each of 55)", ["divide by its own 10 s median -> % change",
                                                             "keep 0.3-5 Hz (drop slow drift + noise)",
                                                             "RMS over last 2 s = activity %"], ORANGE)
box(49, y3, 36, h3, "Compare with 'still' baseline", ["auto: quietest 20% of last minute", "or: 10 s 'Calibrate still'",
                                                       "ratio per channel = activity / baseline"], ORANGE)
box(91, y3, 26, h3, "Motion score", ["median of the 55 ratios", "in dB; > 3 dB = 'Movement'",
                                      "median: one noisy channel", "can't trigger it"], ORANGE)
box(123, y3, 33, h3, "Web page (WebSocket)", ["heatmap: 55 channels x 30 s", "bars: activity per channel",
                                               "|H| vs frequency now", "fluctuation spectrum", "record to .npz"], SUB)
arrow(140, y2, 23, y3 + h3, None)
arrow(43, y3 + h3 / 2, 49, y3 + h3 / 2)
arrow(85, y3 + h3 / 2, 91, y3 + h3 / 2)
arrow(117, y3 + h3 / 2, 123, y3 + h3 / 2)
arrow(148, y2, 145, y3 + h3, None)
ax.text(150.5, 30.5, "all 55\nchannels", color=SUB, fontsize=8.5, ha="left")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "block_diagram.png")
fig.savefig(out, dpi=130, facecolor=BG)
print(out)
