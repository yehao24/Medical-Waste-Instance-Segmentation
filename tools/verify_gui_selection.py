"""Replay E4_a05_1_validation_selection_policy_v1 from the two validation CSVs.

This checks the archived selection for Table S13. It does not run inference,
rescore predictions, use test data or change GUI settings.
"""

import csv
import math
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results"
GRID = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2,
        0.225, 0.25, 0.275, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8)
MAX_RECALL_DROP = 0.002
MIN_AUTO_PRECISION = 0.95


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select_model(rows):
    if sorted(int(r["seed"]) for r in rows) != [2026, 2027, 2028]:
        raise ValueError("Expected three validation seeds.")
    metrics = ("validation_mask_ap", "validation_ap75", "validation_fixed_f1_at_0_25")
    for r in rows:
        if r["model"] != "A05-1" or any(not 0 <= float(r[k]) <= 1 for k in metrics):
            raise ValueError("Invalid A05-1 validation record.")
    return max(rows, key=lambda r: (*[float(r[k]) for k in metrics], -int(r["seed"])))


def select_thresholds(rows):
    review = max(rows, key=lambda r: (r["f1"], -r["critical_miss_rate"],
                                      -r["false_alarms_per_image"], r["threshold"]))["threshold"]
    lower = [r for r in rows if r["threshold"] <= review]
    recall_limit = max(r["recall"] for r in lower) - MAX_RECALL_DROP
    floor = max(r["threshold"] for r in lower if r["recall"] >= recall_limit)
    upper = [r for r in rows if r["threshold"] >= review]
    eligible = [r for r in upper if r["precision"] >= MIN_AUTO_PRECISION]
    if eligible:
        auto = min(eligible, key=lambda r: (r["threshold"], -r["recall"]))
    else:
        auto = max(upper, key=lambda r: (r["precision"], r["recall"], -r["threshold"]))
    return floor, review, auto["threshold"]


def main():
    model = select_model(read_rows("gui_validation.csv"))
    sweep = [{k: float(v) for k, v in r.items()} for r in read_rows("gui_threshold_sweep.csv")]
    if tuple(sorted(r["threshold"] for r in sweep)) != GRID:
        raise ValueError("Expected one row for each of the 23 validation thresholds.")
    for r in sweep:
        if not all(math.isfinite(x) and x >= 0 for x in r.values()):
            raise ValueError("Invalid validation metric.")
        tp, fp, fn = (r[k] for k in ("tp", "fp", "fn"))
        if not all(x.is_integer() for x in (tp, fp, fn)) or tp + fn != 660 or tp + fp == 0:
            raise ValueError("Invalid counts for the 660 validation instances.")
        metrics = (tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn))
        if any(abs(r[k] - x) > 1e-12 for k, x in zip(("precision", "recall", "f1"), metrics)):
            raise ValueError("Precision, recall or F1 disagrees with the validation counts.")
        if r["threshold"] == 0.25 and abs(r["f1"] - float(model["validation_fixed_f1_at_0_25"])) > 1e-12:
            raise ValueError("The sweep and selected model disagree at confidence 0.25.")
    floor, review, auto = select_thresholds(sweep)
    seed = int(model["seed"])
    print(f"A05-1 seed={seed}  predict_floor={floor:.2f}  review={review:.2f}  auto={auto:.2f}")
    if (seed, floor, review, auto) != (2028, 0.06, 0.60, 0.60):
        raise ValueError("Selection differs from the archived model and Table S13.")
    print("PASS (3 validation seeds, 23 thresholds)")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
