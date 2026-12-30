"""Cross-framework COCO AP and score-ordered fixed-threshold matching."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from comparison_common import PROTOCOL, read_json, write_json


def encode_mask(array):
    rle = mask_utils.encode(np.asfortranarray(np.asarray(array, dtype=np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def valid_mean(array):
    values = np.asarray(array)
    values = values[values >= 0]
    return float(values.mean()) if values.size else None


def empty_results(gt):
    dt = COCO()
    dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": []}
    dt.createIndex()
    return dt


def validate_predictions(gt, predictions):
    for item in predictions:
        if item["image_id"] not in gt.imgs or item["category_id"] not in gt.cats:
            raise ValueError("Prediction ID is outside the frozen COCO contract")
        score = float(item["score"])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid prediction confidence")
        image = gt.imgs[item["image_id"]]
        if list(item["segmentation"]["size"]) != [image["height"], image["width"]]:
            raise ValueError("Prediction mask was not restored to original image size")
        if len(item["bbox"]) != 4 or not np.isfinite(item["bbox"]).all() or min(item["bbox"][2:]) < 0:
            raise ValueError("Invalid xywh prediction box")


def coco_metrics(gt, predictions, kind):
    fields = ("image_id", "category_id", "score", "segmentation" if kind == "segm" else "bbox")
    public = [{key: item[key] for key in fields} for item in predictions]
    dt = gt.loadRes(public) if public else empty_results(gt)
    evaluator = COCOeval(gt, dt, kind)
    evaluator.params.maxDets = PROTOCOL["max_dets"]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"]
    area = list(evaluator.params.areaRngLbl).index("all")
    result = {}
    for maximum in (100, 300):
        m = list(evaluator.params.maxDets).index(maximum)
        result[f"ap_{maximum}"] = valid_mean(precision[:, :, :, area, m])
        for threshold, label in ((0.5, "ap50"), (0.75, "ap75")):
            t = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, threshold))[0])
            result[f"{label}_{maximum}"] = valid_mean(precision[t, :, :, area, m])
    m = list(evaluator.params.maxDets).index(300)
    result["per_class_ap_300"] = {str(cid): valid_mean(precision[:, :, k, area, m])
                                  for k, cid in enumerate(evaluator.params.catIds)}
    return result


def fixed_metrics(gt, predictions, kind):
    by_image = defaultdict(list)
    for item in predictions:
        if item["score"] >= PROTOCOL["fixed_conf"]:
            by_image[item["image_id"]].append(item)
    counts = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in gt.cats}
    per_image = []
    for image_id in gt.imgs:
        annotations = gt.imgToAnns.get(image_id, [])
        selected = sorted(by_image[image_id], key=lambda p: p["score"], reverse=True)[:300]
        image_counts = {"image_id": image_id, "tp": 0, "fp": 0, "fn": 0}
        for cid in gt.cats:
            truth = [a for a in annotations if a["category_id"] == cid and not a.get("iscrowd", 0)]
            pred = [p for p in selected if p["category_id"] == cid]
            used, tp = set(), 0
            if truth and pred:
                left = [p["segmentation"] if kind == "segm" else p["bbox"] for p in pred]
                right = [gt.annToRLE(a) if kind == "segm" else a["bbox"] for a in truth]
                ious = mask_utils.iou(left, right, [0] * len(truth))
                for row in ious:
                    available = [j for j in range(len(truth)) if j not in used]
                    if available:
                        best = max(available, key=lambda j: row[j])
                        if row[best] >= PROTOCOL["fixed_iou"]:
                            used.add(best)
                            tp += 1
            values = {"tp": tp, "fp": len(pred) - tp, "fn": len(truth) - tp}
            for key, value in values.items():
                counts[cid][key] += value
                image_counts[key] += value
        per_image.append(image_counts)
    def rates(value):
        tp, fp, fn = (value[k] for k in ("tp", "fp", "fn"))
        return dict(value, precision=tp / (tp + fp) if tp + fp else 0.,
                    recall=tp / (tp + fn) if tp + fn else 0.,
                    f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
    total = rates({key: sum(c[key] for c in counts.values()) for key in ("tp", "fp", "fn")})
    per_class = {str(cid): dict(rates(value), name=gt.cats[cid]["name"]) for cid, value in counts.items()}
    present = [value for value in per_class.values() if value["tp"] + value["fn"] > 0]
    total.update({f"macro_{key}": float(np.mean([value[key] for value in present])) if present else None
                  for key in ("precision", "recall", "f1")})
    return {"micro": total, "per_class": per_class, "per_image": per_image}


def evaluate(gt_path, predictions, output=None):
    gt = COCO(str(gt_path))
    validate_predictions(gt, predictions)
    metrics = {"protocol": PROTOCOL}
    for kind, label in (("segm", "mask"), ("bbox", "bbox")):
        metrics[label] = dict(coco_metrics(gt, predictions, kind), fixed=fixed_metrics(gt, predictions, kind))
    if output:
        write_json(output, metrics)
    return metrics
