"""Check nine saved YOLO26 runs against the paper's unified test metrics."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

from pycocotools.coco import COCO

from main_metrics import coco_metrics, fixed_metrics, validate_predictions
from rebuild_test_gt import rebuild


REFERENCE = Path(__file__).resolve().parents[1] / "results"
LEGACY_SHA256 = "1ce7653e9a1cbb05ae97bec389e89733ef883c12a518e8b5568d55c6d367fdea"
RUNS = [(exp, seed) for exp in ("B03", "A01", "A05-1") for seed in (2026, 2027, 2028)]
METRICS = ("mask_ap", "ap50", "ap75", "precision", "recall", "f1")
COUNTS = ("tp", "fp", "fn")


def checked_json(path, expected):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name}: SHA-256 {digest}, expected {expected}.")
    return json.loads(raw)


def reference_data(table_path, hashes_path):
    with table_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {f"{exp}_seed{seed}" for exp, seed in RUNS}
    table = {f"{r['experiment_id']}_seed{r['seed']}": r for r in rows}
    hashes = json.loads(hashes_path.read_bytes())
    if "runs" in hashes:  # The archived unified_evaluation.json also carries hashes.
        hashes = {f"{r['experiment_id']}_seed{r['seed']}": r["prediction_sha256"]
                  for r in hashes["runs"]}
    if len(rows) != len(expected) or set(table) != expected or set(hashes) != expected:
        raise ValueError("Expected exactly three strategies and three seeds in both references.")
    return table, hashes


def remap(old, new):
    def pairs(field, key):
        def index(data):
            records = data[field]
            mapping = {key(item): item["id"] for item in records}
            if len(mapping) != len(records) or len(set(mapping.values())) != len(records):
                raise ValueError(f"Ambiguous {field} identifiers.")
            return mapping
        src, dst = index(old), index(new)
        if src.keys() != dst.keys():
            raise ValueError(f"Old and new {field} do not match.")
        return {src[k]: dst[k] for k in src}

    images = pairs("images", lambda i: (Path(i["file_name"]).name, i["width"], i["height"]))
    classes = pairs("categories", lambda c: c["name"].strip().lower().lstrip("_"))
    previous = Counter((images[a["image_id"]], classes[a["category_id"]])
                       for a in old["annotations"])
    current = Counter((a["image_id"], a["category_id"]) for a in new["annotations"])
    if previous != current:
        raise ValueError("Per-image instance counts by class differ.")
    return images, classes


def prediction_path(args, experiment, seed):
    key = f"{experiment}_seed{seed}"
    if args.predictions is not None:
        return args.predictions / f"{key}.json"
    if seed == 2026:
        folder = args.repair_root / "medical_waste_formal_eval_m1_v1" / "yolo_b03_a01_a05"
        name = experiment
    else:
        tag = {"B03": "b03_repair_grouped_v1",
               "A01": "a01_repair_grouped_hard_oversample_v1",
               "A05-1": "a05_1_repair_grouped_small_danger_cp_lite_v1"}[experiment]
        folder = args.repair_root / f"yolo26m_seg_1024_{tag}_seed{seed}" / "formal_eval_m1_protocol"
        name = key
    return folder / "experiments" / name / "test" / "coco_predictions_segm.json"


def verify(args):
    table, hashes = reference_data(args.table, args.hashes)
    old = checked_json(args.old_gt, LEGACY_SHA256)
    new = rebuild(args.dataset_root, args.classes_yaml)
    images, classes = remap(old, json.loads(new))
    print("Verified both GT hashes and aligned 214 images, 37 classes, 686 instances.", flush=True)
    print("run", *METRICS, *COUNTS, "status", flush=True)
    passed = 0
    max_delta = 0.0
    for experiment, seed in RUNS:
        key = f"{experiment}_seed{seed}"
        reference = table[key]
        try:
            predictions = checked_json(prediction_path(args, experiment, seed), hashes[key])
            for p in predictions:
                p["image_id"] = images[p["image_id"]]
                p["category_id"] = classes[p["category_id"]]
            # COCOeval mutates annotation segmentations. Start fresh for each run.
            with redirect_stdout(io.StringIO()):
                gt = COCO()
                gt.dataset = json.loads(new)
                gt.createIndex()
                validate_predictions(gt, predictions)
                ap = coco_metrics(gt, predictions, "segm")
                fixed = fixed_metrics(gt, predictions, "segm")["micro"]
            values = {"mask_ap": ap["ap_300"], "ap50": ap["ap50_300"], "ap75": ap["ap75_300"],
                      **{name: fixed[name] for name in METRICS[3:] + COUNTS}}
            deltas = {name: abs(values[name] - float(reference[name])) for name in METRICS}
            max_delta = max(max_delta, *deltas.values())
            errors = [name for name in METRICS if not deltas[name] <= 1e-12]
            errors += [name for name in COUNTS if values[name] != int(reference[name])]
            print(key, *(f"{values[name]:.10f}" for name in METRICS),
                  *(values[name] for name in COUNTS), "FAIL" if errors else "PASS", flush=True)
            for name in errors:
                print(f"  {name}: got {values[name]}, expected {reference[name]}", flush=True)
            if not errors:
                passed += 1
        except (KeyError, ValueError, TypeError, OSError) as error:
            print(f"{key} FAIL {error}", flush=True)
    print(f"{passed}/{len(RUNS)} runs passed. Maximum absolute metric difference "
          f"across computed runs: {max_delta:.17g}")
    return int(passed != len(RUNS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root of the YOLO test split.")
    parser.add_argument("--classes-yaml", type=Path, required=True, help="A05-1 class names.")
    parser.add_argument("--old-gt", type=Path, required=True, help="Original COCO test JSON for ID mapping.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path, help="Directory of <experiment>_seed<seed>.json files.")
    group.add_argument("--repair-root", type=Path, help="Original result/repair directory.")
    parser.add_argument("--table", type=Path, default=REFERENCE / "global_raw.csv")
    parser.add_argument("--hashes", type=Path, default=REFERENCE / "main_hashes.json")
    args = parser.parse_args()
    try:
        return verify(args)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
