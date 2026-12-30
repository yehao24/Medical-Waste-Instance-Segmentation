"""Verify seven seed-2026 MMDetection runs against the published test results.

From the repository root, with the original private inputs:
  python tools/verify_comparison.py --dataset-root private_inputs/dataset --results-root private_inputs/results

Under --results-root each <model_id>/seed2026/ must contain resolved_config.json
and evaluation/test/{metrics,predictions}.json. SHA-256 covers the original bytes.
The config is checked for identity only. No training or inference is performed.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys

from pycocotools.coco import COCO

from main_metrics import PROTOCOL, coco_metrics, fixed_metrics, validate_predictions
from rebuild_test_gt import rebuild
from verify_diagnostics import CONFIG, compute, read_data, records
from verify_main import COUNTS, REFERENCE, checked_json


MODELS = ("mask_rcnn_r50", "cascade_mask_rcnn_r50", "solov2_r50",
          "solov2_light_r18", "queryinst_r50", "yolact_r50", "rtmdet_ins_tiny")
SCORES = ("mask_map50_95", "mask_map50", "mask_map75", "precision", "recall", "mask_f1")
LABELS = [f"R{i}" for i in range(8)] + ["BG"]


def references(gt):
    hashes = read_data(REFERENCE / "mmdet_hashes.json")
    rows = [r for r in records(REFERENCE / "comparison_seed2026.csv") if r["model_id"] in MODELS]
    table = {r["model_id"]: r for r in rows}
    if len(rows) != len(MODELS) or set(table) != set(MODELS) or set(hashes) != set(MODELS):
        raise ValueError("Expected exactly seven MMDetection runs in both references.")
    if any((r["seed"], r["split"]) != ("2026", "test") for r in rows):
        raise ValueError("Expected seed 2026 and split test.")
    names = {c["id"]: c["name"] for c in gt["categories"]}
    mapping = records(CONFIG / "categories_routes.csv")
    if len(mapping) != 37 or {int(r["category_id"]): r["name"] for r in mapping} != names:
        raise ValueError("Route classes differ from the verified test GT.")
    routes = {int(r["category_id"]): LABELS[:-1].index(r["route"]) for r in mapping}
    matrices = read_data(REFERENCE / "route_counts_seed2026.json")
    if (matrices["row"], matrices["column"], matrices["labels"]) != (
            "prediction", "ground_truth", LABELS):
        raise ValueError("Unexpected route matrix axes or labels.")
    return hashes, table, routes, matrices["counts"]


def check_scores(ap, micro, row, source):
    values = dict(zip(SCORES, (ap["ap_300"], ap["ap50_300"], ap["ap75_300"],
                               micro["precision"], micro["recall"], micro["f1"])))
    diffs = {k: abs(values[k] - float(row[k])) for k in SCORES}
    for key, delta in diffs.items():
        if not math.isfinite(delta) or delta > 1e-12:
            raise ValueError(f"{source} {key} = {values[key]}, expected {row[key]}.")
    for key in COUNTS:
        if micro[key] != int(row[key]):
            raise ValueError(f"{source} {key} = {micro[key]}, expected {row[key]}.")
    return max(diffs.values())


def verify_run(folder, hashes, raw, gt, routes, row, matrix):
    test = folder / "evaluation" / "test"
    checked_json(folder / "resolved_config.json", hashes["resolved_config.json"])
    saved = checked_json(test / "metrics.json", hashes["metrics.json"])
    predictions = checked_json(test / "predictions.json", hashes["predictions.json"])
    if any(saved["protocol"][k] != v for k, v in PROTOCOL.items()):
        raise ValueError("Saved evaluation settings differ from the published protocol.")
    mask = saved["mask"]
    saved_diff = check_scores(mask, mask["fixed"]["micro"], row, "saved")

    # Predictions already use the rebuilt GT IDs. COCOeval mutates its copy.
    with redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = json.loads(raw)
        coco.createIndex()
        validate_predictions(coco, predictions)
        ap = coco_metrics(coco, predictions, "segm")
        micro = fixed_metrics(coco, predictions, "segm")["micro"]
    actual_diff = check_scores(ap, micro, row, "recomputed")
    if compute(gt, predictions, routes)["counts"] != matrix:
        raise ValueError("Recomputed 9x9 route counts differ.")
    return saved_diff, actual_diff


def verify(args):
    raw = rebuild(args.dataset_root, CONFIG / "classes.yaml")
    gt = json.loads(raw)
    hashes, table, routes, matrices = references(gt)
    print("Verified test GT hash, class mapping and route axes.", flush=True)
    passed = 0
    for model in MODELS:
        try:
            folder = args.results_root / model / "seed2026"
            saved, actual = verify_run(folder, hashes[model], raw, gt, routes,
                                       table[model], matrices[model])
            print(f"{model} PASS 3 hashes, TP/FP/FN, route counts, maximum absolute score "
                  f"difference (saved {saved:.17g}, recomputed {actual:.17g})", flush=True)
            passed += 1
        except (OSError, KeyError, ValueError, TypeError, AssertionError) as error:
            print(f"{model} FAIL {type(error).__name__} {error}", flush=True)
    print(f"{passed}/{len(MODELS)} MMDetection runs passed.")
    return int(passed != len(MODELS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root with images/test and labels/test.")
    parser.add_argument("--results-root", type=Path, required=True, help="Directory containing the seven model folders.")
    try:
        return verify(parser.parse_args())
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
