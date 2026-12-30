"""Verify both route IoU thresholds for the nine main runs (Table 1, S12, Fig. S5)."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
from pycocotools import mask as mu

import verify_main as main_eval
from verify_diagnostics import CONFIG, read_data, records, rle


THRESHOLDS = (0.5, 0.75)
RATES = ("critical_miss_rate", "critical_cross_route_rate", "danger_to_r0_rate", "r0_to_danger_rate")
DISPLAY = ("route_macro_f1", *RATES, "false_alarms_per_image")
COUNTS = ("kept_predictions", "matched_instances")


def route_metrics(matrix, matched_iou, images):
    """Rows are predicted routes, columns are true routes. BG is index 8."""
    support = matrix[:, :8].sum(axis=0)
    predicted = matrix[:8, :].sum(axis=1)
    hits = matrix.diagonal()[:8]
    critical = [2, 4, 5]
    if (support == 0).any() or not matched_iou:
        raise ValueError("Missing support or matches for this fixed test cohort.")
    critical_n = int(support[critical].sum())
    missed = int(matrix[8, critical].sum())
    crossed = critical_n - missed - int(hits[critical].sum())
    return {
        "route_macro_f1": mean(float(x) for x in 2 * hits / (support + predicted)),
        "critical_miss_rate": missed / critical_n,
        "critical_cross_route_rate": crossed / critical_n,
        "danger_to_r0_rate": int(matrix[0, 1:6].sum()) / int(support[1:6].sum()),
        "r0_to_danger_rate": int(matrix[1:6, 0].sum()) / int(support[0]),
        "false_alarms_per_image": int(matrix[:8, 8].sum()) / images,
        "predicted_r7_per_image": int(predicted[7]) / images,
        "kept_predictions": int(predicted.sum()),
        "matched_instances": len(matched_iou),
        "mean_matched_iou": mean(matched_iou),
        **{f"R{i}_recall": int(hits[i]) / int(support[i]) for i in range(8)},
    }


def compute_both(gt, predictions, routes):
    """Share IoUs, but restart class-agnostic greedy matching for each threshold."""
    annotations, candidates = defaultdict(list), defaultdict(list)
    for ann in gt["annotations"]:
        if ann.get("iscrowd", 0) or ann.get("ignore", False):
            raise ValueError("Unexpected ignored instance in the frozen ground truth.")
        annotations[ann["image_id"]].append(ann)
    for pred in predictions:
        if float(pred["score"]) >= 0.25:
            candidates[pred["image_id"]].append(pred)
    matrices = {t: np.zeros((9, 9), dtype=np.int64) for t in THRESHOLDS}
    matched = {t: [] for t in THRESHOLDS}
    kept = 0
    for image in gt["images"]:
        truth = annotations[image["id"]]
        preds = sorted(candidates[image["id"]], key=lambda p: (-float(p["score"]), p["category_id"]))[:300]
        kept += len(preds)
        ious = (mu.iou([rle(p, image) for p in preds], [rle(g, image) for g in truth],
                       [0] * len(truth)) if preds and truth else None)
        for t, matrix in matrices.items():
            remaining = set(range(len(truth)))
            for pi, pred in enumerate(preds):
                best = max(remaining, key=lambda g: (float(ious[pi, g]), -g), default=None)
                actual = 8
                if best is not None and float(ious[pi, best]) >= t:
                    remaining.remove(best)
                    matched[t].append(float(ious[pi, best]))
                    actual = routes[truth[best]["category_id"]]
                matrix[routes[pred["category_id"]], actual] += 1
            for gi in remaining:
                matrix[8, routes[truth[gi]["category_id"]]] += 1
    for t, matrix in matrices.items():
        if (matrix[:, :8].sum() != len(gt["annotations"]) or matrix[:8, :].sum() != kept
                or matrix[:8, :8].sum() != len(matched[t]) or matrix[8, 8] != 0):
            raise ValueError("Route counts do not conserve instances.")
        yield t, matrix, route_metrics(matrix, matched[t], len(gt["images"]))


def run(args):
    base = main_eval.REFERENCE
    table, hashes = main_eval.reference_data(base / "global_raw.csv", base / "main_hashes.json")
    old = main_eval.checked_json(args.old_gt, main_eval.LEGACY_SHA256)
    gt = json.loads(main_eval.rebuild(args.dataset_root, args.classes_yaml))
    images, classes = main_eval.remap(old, gt)
    # validate_predictions needs only the image and category indexes.
    coco = SimpleNamespace(imgs={i["id"]: i for i in gt["images"]},
                           cats={c["id"]: c for c in gt["categories"]})
    mapping = records(CONFIG / "categories_routes.csv")
    if len(mapping) != 37 or {int(r["category_id"]): r["name"] for r in mapping} != {
            c["id"]: c["name"] for c in gt["categories"]}:
        raise ValueError("Frozen route mapping and current annotations differ.")
    if {r["route"] for r in mapping} != {f"R{i}" for i in range(8)}:
        raise ValueError("Unexpected route labels.")
    routes = {int(r["category_id"]): int(r["route"][1:]) for r in mapping}
    anchor = read_data(base / "route_counts_seed2026.json")
    if (anchor["row"], anchor["column"], anchor["labels"]) != (
            "prediction", "ground_truth", [f"R{i}" for i in range(8)] + ["BG"]):
        raise ValueError("Invalid matrix labels.")
    rows = records(base / "routes_raw.csv")
    expected = {(r["method"], int(r["seed"]), float(r["iou"])): r for r in rows}
    keys = {(r["method"], int(r["seed"]), t) for r in table.values() for t in THRESHOLDS}
    if len(rows) != 18 or len(expected) != 18 or set(expected) != keys:
        raise ValueError("Expected one row per method, seed and threshold.")
    passed = matrices = n_floats = 0
    max_delta = 0.0
    grouped = defaultdict(list)
    for exp, seed in main_eval.RUNS:
        key = f"{exp}_seed{seed}"
        method = table[key]["method"]
        preds = main_eval.checked_json(main_eval.prediction_path(args, exp, seed), hashes[key])
        for p in preds:
            p["image_id"] = images[p["image_id"]]
            p["category_id"] = classes[p["category_id"]]
        main_eval.validate_predictions(coco, preds)
        for t, matrix, metrics in compute_both(gt, preds, routes):
            ref = expected[method, seed, t]
            if set(ref) != {"method", "seed", "iou", *metrics}:
                raise ValueError("Route metric columns differ.")
            deltas = {k: abs(v - float(ref[k])) for k, v in metrics.items() if k not in COUNTS}
            n_floats += len(deltas)
            max_delta = max(max_delta, *deltas.values())
            errors = [k for k, d in deltas.items() if not math.isfinite(d) or d > 1e-12]
            errors.extend(k for k in COUNTS if metrics[k] != int(ref[k]))
            if seed == 2026 and t == 0.5:
                if matrix.tolist() != anchor["counts"][exp]:
                    errors.append("seed 2026 matrix differs")
                else:
                    matrices += 1
            grouped[method, t].append(metrics)
            passed += int(not errors)
            print(key, f"IoU={t:.2f}", "FAIL " + ", ".join(errors) if errors else "PASS", flush=True)
    print(f"{passed}/18 rows, {n_floats} floats, {len(rows) * len(COUNTS)} counts, "
          f"maximum absolute difference {max_delta:.17g}, {matrices}/3 matrices.")
    if passed != len(rows) or matrices != 3:
        return 1
    print("Mean +/- sample SD, rates as percentages:", *DISPLAY)
    for (method, threshold), group in grouped.items():
        values = []
        for field in DISPLAY:
            v = [r[field] * (100 if field in RATES else 1) for r in group]
            digits = 4 if field == "route_macro_f1" else 3
            values.append(f"{mean(v):.{digits}f}+/-{stdev(v):.{digits}f}")
        print(method, f"IoU={threshold:.2f}", *values)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--classes-yaml", type=Path, required=True)
    parser.add_argument("--old-gt", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--predictions", type=Path)
    inputs.add_argument("--repair-root", type=Path)
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
