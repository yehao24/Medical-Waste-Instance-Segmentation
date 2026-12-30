"""Redraw Figure S1 from the five seed-2026 validation logs. Requires Matplotlib."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


RESULTS = Path(__file__).resolve().parents[1] / "results"
SERIES = {
    "B03": ("Baseline", "#cb5943"),
    "A01": ("HCO", "#4296c1"),
    "A05-1": ("HCO + RTCP-Lite", "#004e7c"),
    "B02": ("YOLO26-M/640", "#cb8c2f"),
    "B01": ("YOLO26-S/640", "#876087"),
}
PANELS = {
    "metrics/mAP50(M)": "Mask AP at 0.50",
    "metrics/mAP50-95(M)": "Mask AP at 0.50–0.95",
    "metrics/recall(M)": "Mask recall",
    "metrics/precision(M)": "Mask precision",
}
# The two markers use the original plotting rule. A tie selects the later epoch.
MARKED = ("A05-1", "B03")
BOX_AP = "metrics/mAP50-95(B)"


def selected_epoch(rows):
    mask_ap = "metrics/mAP50-95(M)"
    return max(range(1, len(rows) + 1),
               key=lambda i: (float(rows[i-1][mask_ap]) + float(rows[i-1][BOX_AP]), i))


def load_curves():
    curves = {name: [] for name in SERIES}
    for filename in ("validation_curves.csv", "validation_curves_B01_B02.csv"):
        with (RESULTS / filename).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["seed"] == "2026":
                    curves[row["experiment_id"]].append(row)
    for name, rows in curves.items():
        epochs = [int(r["epoch"]) for r in rows]
        if epochs != list(range(1, 191 if name == "A05-1" else 201)):
            raise ValueError(f"Missing, duplicate or unordered epochs for {name}")
        if any(not 0 <= float(row[k]) <= 1 for row in rows for k in PANELS):
            raise ValueError(f"Invalid mask metric for {name}")
    with (RESULTS / "figure_s1_box_ap.csv").open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            name, epoch = item["experiment_id"], int(item["epoch"])
            if name not in MARKED or item["seed"] != "2026" or not 1 <= epoch <= len(curves[name]):
                raise ValueError("Unknown run or epoch in Figure S1 box AP data")
            row = curves[name][epoch - 1]
            if BOX_AP in row or not 0 <= float(item[BOX_AP]) <= 1:
                raise ValueError("Duplicate or invalid box AP")
            row[BOX_AP] = item[BOX_AP]
    if any(BOX_AP not in r for name in MARKED for r in curves[name]):
        raise ValueError("Missing box AP for a marked series")
    return curves


def draw_panel(ax, curves, key, title, letter):
    ax.set(title=title, xlabel="Epoch", xlim=(0, 200), ylim=(0, 1), xticks=range(0, 201, 50))
    ax.text(-0.085, 1.03, letter, transform=ax.transAxes, weight="bold", fontsize=14)
    zoom = ax.inset_axes([0.42, 0.12, 0.54, 0.39])
    tail = []
    for name in ("B01", "B02", "A01", "B03", "A05-1"):
        color = SERIES[name][1]
        raw = [float(r[key]) for r in curves[name]]
        epochs = range(1, len(raw) + 1)
        smooth = [mean(raw[max(0, i - 4):i + 1]) for i in range(len(raw))]
        tail.extend(raw[59:])
        for axis in (ax, zoom):
            axis.plot(epochs, raw, color=color, lw=0.65, alpha=0.23)
            axis.plot(epochs, smooth, color=color, lw=1.8 if axis is ax else 1.35)
            if key == "metrics/mAP50-95(M)" and name in MARKED:
                epoch = selected_epoch(curves[name])
                value = raw[epoch - 1]
                axis.plot(epoch, value, "*", color=color, ms=11, mec="black", mew=0.65, zorder=10)
    pad = max(0.004, 0.08 * (max(tail) - min(tail)))
    lo, hi = math.floor((min(tail) - pad) * 100) / 100, math.ceil((max(tail) + pad) * 100) / 100
    zoom.set(xlim=(60, 200), ylim=(lo, hi), xticks=[60, 120, 180], yticks=[lo, (lo + hi) / 2, hi])
    zoom.tick_params(labelsize=8)
    for axis in (ax, zoom):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", lw=0.55, alpha=0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New PNG file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose an unused .png output path.")
    curves = load_curves()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=0.86, wspace=0.2, hspace=0.32)
    for ax, (key, title), letter in zip(axes.flat, PANELS.items(), "abcd"):
        draw_panel(ax, curves, key, title, letter)
    handles = [Line2D([], [], color=c, lw=2.5, label=s) for s, c in SERIES.values()]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.text(0.5, 0.917, "Seed 2026     ·     Faint lines show raw scores     ·     "
             "Bold lines show trailing 5-epoch means     ·     ★  Selected checkpoint", ha="center")
    with args.output.open("xb") as out:
        fig.savefig(out, format="png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
