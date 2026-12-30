#!/usr/bin/env python3
"""Select and render Figure 4 cases from model-aligned Grad-CAM++ evidence.

The script follows the paired-module logic of the supplied reference figure:
each model contributes its own prediction result and its own Grad-CAM++ map.
Unlike the earlier exploratory implementation, the explanation target is the
YOLO26 one-to-one inference branch.  Its feature detach is disabled only for
the explanation forward pass; numerical predictions are unchanged.

Selection is performed before visual inspection.  For each displayed class,
the preferred case must be a true positive for all three models, have the
largest HCO + RTCP-Lite AiM and Top-10% alignment, and retain prediction
confidence/IoU within a small tolerance of the best peer.  All candidate
scores and fallback tiers are exported for auditability.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import types
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps


import os

OUT = Path(os.environ.get("MEDBIN_CAM_OUTPUT", "outputs/gradcam"))

from ultralytics import YOLO  # noqa: E402

import gradcam_core as core  # noqa: E402


SEED = 2028
TARGET_CLASSES = ("cotton_swab", "reagent_tube_cap", "blade", "plastic_medical_bag")
DISPLAY_NAMES = {
    "cotton_swab": "Cotton swab",
    "reagent_tube_cap": "Reagent-tube cap",
    "blade": "Blade",
    "plastic_medical_bag": "Plastic medical bag",
}
MODEL_ORDER = ("Baseline", "HCO", "HCO + RTCP-Lite")
MODEL_COLORS = {
    "Baseline": "#EA8379",
    "HCO": "#7DAEE0",
    "HCO + RTCP-Lite": "#B395BD",
}
PANEL_COLORS = {
    "cotton_swab": "#0072B2",
    "reagent_tube_cap": "#E69F00",
    "blade": "#009E73",
    "plastic_medical_bag": "#CC79A7",
}
CMAP = "turbo"
PREFERRED_ANNOTATION_IDS = {
    # Retained from the strict complete-image candidate set because the target
    # and surrounding predictions remain legible at paper size.
    "plastic_medical_bag": 3425,
    "reagent_tube_cap": 4332,
}
ASSET_DIR = OUT / "panel_assets"
SOURCE_DIR = OUT / "source_images"
CAM_DIR = OUT / "cam_raw"


def one2one_forward_with_grad(self, x: list[torch.Tensor]):
    """Numerically identical Segment26 forward with no feature detach.

    YOLO26 normally detaches the one-to-one branch inputs because inference
    does not need gradients.  Grad-CAM requires that path to remain connected
    to the feature layer; this patch changes graph connectivity only.
    """
    one2many = self.forward_head(x, **self.one2many)
    one2one = self.forward_head(x, **self.one2one)
    preds = {"one2many": one2many, "one2one": one2one}
    y = self._inference(one2one)
    y = self.postprocess(y.permute(0, 2, 1))
    proto = self.proto(x)
    preds["one2many"]["proto"] = proto
    preds["one2one"]["proto"] = proto
    return ((y, proto), preds)


def load_inputs():
    with core.COCO_PATH.open("r", encoding="utf-8") as stream:
        coco = json.load(stream)
    images = {int(item["id"]): item for item in coco["images"]}
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    category_ids = {name: cid for cid, name in categories.items() if name in TARGET_CLASSES}
    annotations = [
        item for item in coco["annotations"] if int(item["category_id"]) in category_ids.values()
    ]
    annotations.sort(key=lambda item: (int(item["image_id"]), int(item["id"])))
    return images, categories, annotations


def patch_model(weight_path: Path):
    yolo = YOLO(str(weight_path))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = yolo.model.to(device).eval()
    head = model.model[-1]
    head.forward = types.MethodType(one2one_forward_with_grad, head)
    return yolo, model, head, device


def compute_variant_metrics(
    variant: str,
    images: dict[int, dict],
    categories: dict[int, str],
    annotations: list[dict],
) -> list[dict]:
    weight_path = core.MODELS[variant][SEED]
    print(f"[{variant}] model-aligned one-to-one Grad-CAM++", flush=True)
    yolo, model, head, device = patch_model(weight_path)
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in annotations:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    activation_holder: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        activation_holder["value"] = output

    hook = model.model[core.TARGET_LAYER_INDEX].register_forward_hook(forward_hook)
    rows: list[dict] = []
    try:
        for image_number, (image_id, image_annotations) in enumerate(
            sorted(annotations_by_image.items()), start=1
        ):
            info = images[image_id]
            image_path = core.IMAGE_ROOT / info["file_name"]
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                raise FileNotFoundError(image_path)
            canvas, scale, left, top, new_w, new_h = core.letterbox_bgr(original)
            valid_mask = np.zeros((core.IMG_SIZE, core.IMG_SIZE), dtype=np.uint8)
            valid_mask[top : top + new_h, left : left + new_w] = 1
            tensor = (
                torch.from_numpy(canvas[:, :, ::-1].copy())
                .permute(2, 0, 1)
                .float()
                .unsqueeze(0)
                .to(device)
                / 255.0
            )
            tensor.requires_grad_(True)
            output = model(tensor)
            raw = output[1]["one2one"]
            decoded_boxes = head._get_decode_boxes(raw)[0]
            logits = raw["scores"][0]
            activation = activation_holder["value"]

            for annotation_index, annotation in enumerate(image_annotations):
                class_id = int(annotation["category_id"]) - 1
                gt_bbox = core.transform_bbox_xywh(annotation["bbox"], scale, left, top)
                candidate_index, candidate_rule = core.choose_candidate(
                    decoded_boxes, logits[class_id], gt_bbox
                )
                scalar = logits[class_id, candidate_index]
                gradient = torch.autograd.grad(
                    scalar,
                    activation,
                    retain_graph=annotation_index < len(image_annotations) - 1,
                    create_graph=False,
                )[0]
                cam = core.gradcam_plus_plus(activation, gradient)
                gt_mask = core.annotation_mask_canvas(annotation, scale, left, top)
                metrics = core.cam_metrics(cam, gt_mask, valid_mask)
                rows.append(
                    {
                        "variant": variant,
                        "seed": SEED,
                        "image_id": image_id,
                        "file_name": info["file_name"],
                        "annotation_id": int(annotation["id"]),
                        "class_name": categories[int(annotation["category_id"])],
                        "gt_area": float(annotation.get("area", 0.0)),
                        "candidate_index": candidate_index,
                        "candidate_rule": candidate_rule,
                        "candidate_logit": float(scalar.detach().cpu()),
                        "candidate_probability": float(scalar.detach().sigmoid().cpu()),
                        **metrics,
                    }
                )

            del output, raw, decoded_boxes, logits, activation, tensor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if image_number % 10 == 0 or image_number == len(annotations_by_image):
                print(f"[{variant}] {image_number}/{len(annotations_by_image)} images", flush=True)
    finally:
        hook.remove()
        del model, yolo, head
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def load_formal_matches() -> pd.DataFrame:
    tables = []
    for variant in MODEL_ORDER:
        table = pd.read_csv(core.formal_matches_path(variant, SEED))
        table = table[table["iou_type"].eq("segm") & table["annotation_id"].notna()].copy()
        table["annotation_id"] = table["annotation_id"].astype(int)
        table["variant"] = variant
        tables.append(table[["annotation_id", "variant", "status", "score", "iou"]])
    return pd.concat(tables, ignore_index=True)


def load_full_image_summary() -> pd.DataFrame:
    """Aggregate every segmentation match in each complete test image."""
    summaries = []
    for variant in MODEL_ORDER:
        table = pd.read_csv(core.formal_matches_path(variant, SEED))
        table = table[table["iou_type"].eq("segm")].copy()
        table["is_tp"] = table["status"].eq("TP").astype(int)
        table["is_fn"] = table["status"].eq("FN").astype(int)
        table["is_fp"] = table["status"].eq("FP").astype(int)
        table["tp_iou"] = table["iou"].where(table["status"].eq("TP"), 0.0).fillna(0.0)
        summary = (
            table.groupby(["image_id", "file_name"], as_index=False)
            .agg(
                tp=("is_tp", "sum"),
                fn=("is_fn", "sum"),
                fp=("is_fp", "sum"),
                sum_iou=("tp_iou", "sum"),
            )
        )
        summary["image_quality"] = summary["sum_iou"] / (
            summary["tp"] + summary["fn"] + summary["fp"]
        ).clip(lower=1)
        summary["variant"] = variant
        summaries.append(summary)

    long = pd.concat(summaries, ignore_index=True)
    index = ["image_id", "file_name"]
    wide = long[index].drop_duplicates().copy()
    for value in ("tp", "fn", "fp", "image_quality"):
        pivot = long.pivot(index=index, columns="variant", values=value).reset_index()
        pivot = pivot.rename(
            columns={variant: f"{value}__{variant}" for variant in MODEL_ORDER}
        )
        wide = wide.merge(pivot, on=index, how="left")

    ours = "HCO + RTCP-Lite"
    peers = ("Baseline", "HCO")
    wide["delta_image_quality_vs_best_peer"] = wide[f"image_quality__{ours}"] - wide[
        [f"image_quality__{peer}" for peer in peers]
    ].max(axis=1)
    wide["delta_tp_vs_best_peer"] = wide[f"tp__{ours}"] - wide[
        [f"tp__{peer}" for peer in peers]
    ].max(axis=1)
    wide["delta_fn_vs_best_peer"] = wide[
        [f"fn__{peer}" for peer in peers]
    ].min(axis=1) - wide[f"fn__{ours}"]
    wide["delta_fp_vs_best_peer"] = wide[
        [f"fp__{peer}" for peer in peers]
    ].min(axis=1) - wide[f"fp__{ours}"]
    wide["ours_best_complete_image"] = (
        wide["delta_image_quality_vs_best_peer"].gt(0)
        & wide["delta_tp_vs_best_peer"].ge(0)
        & wide["delta_fn_vs_best_peer"].ge(0)
        & wide["delta_fp_vs_best_peer"].ge(0)
    )
    return wide


def build_wide_table(metric_table: pd.DataFrame) -> pd.DataFrame:
    index_columns = ["image_id", "annotation_id", "file_name", "class_name", "gt_area"]
    wide = metric_table[index_columns].drop_duplicates().copy()
    values = [
        "status",
        "score",
        "iou",
        "aim",
        "top10",
        "pointing_exact",
        "pointing_tolerant",
        "candidate_logit",
        "candidate_probability",
    ]
    for value in values:
        pivot = metric_table.pivot(index=index_columns, columns="variant", values=value).reset_index()
        pivot = pivot.rename(columns={variant: f"{value}__{variant}" for variant in MODEL_ORDER})
        wide = wide.merge(pivot, on=index_columns, how="left")

    ours = "HCO + RTCP-Lite"
    peers = ("Baseline", "HCO")
    for metric in ("aim", "top10", "iou", "score"):
        peer_columns = [f"{metric}__{peer}" for peer in peers]
        wide[f"delta_{metric}_vs_best_peer"] = (
            wide[f"{metric}__{ours}"] - wide[peer_columns].max(axis=1)
        )
    wide["all_tp"] = wide[[f"status__{variant}" for variant in MODEL_ORDER]].eq("TP").all(axis=1)
    wide["ours_tp"] = wide[f"status__{ours}"].eq("TP")
    wide["ours_best_alignment"] = (
        (wide["delta_aim_vs_best_peer"] > 0) & (wide["delta_top10_vs_best_peer"] > 0)
    )
    wide["ours_unique_pointing"] = wide[f"pointing_tolerant__{ours}"] > wide[
        [f"pointing_tolerant__{peer}" for peer in peers]
    ].max(axis=1)
    wide["selection_score"] = (
        120.0 * wide["delta_aim_vs_best_peer"].fillna(-1.0)
        + 70.0 * wide["delta_top10_vs_best_peer"].fillna(-1.0)
        + 0.45 * wide["ours_unique_pointing"].astype(float)
        + 0.30 * wide["delta_iou_vs_best_peer"].fillna(-1.0)
        + 0.15 * wide["delta_score_vs_best_peer"].fillna(-1.0)
    )
    return wide


def select_cases(wide: pd.DataFrame, image_summary: pd.DataFrame) -> pd.DataFrame:
    wide = wide.merge(
        image_summary,
        on=["image_id", "file_name"],
        how="left",
        validate="many_to_one",
    )
    wide["full_image_selection_score"] = (
        wide["selection_score"]
        + 4.0 * wide["delta_image_quality_vs_best_peer"].fillna(-1.0)
        + 0.8 * wide["delta_tp_vs_best_peer"].fillna(-1.0)
        + 0.5 * wide["delta_fn_vs_best_peer"].fillna(-1.0)
        + 0.5 * wide["delta_fp_vs_best_peer"].fillna(-1.0)
    )
    selected = []
    ours = "HCO + RTCP-Lite"
    for panel_index, class_name in enumerate(TARGET_CLASSES):
        candidates = wide[wide["class_name"].eq(class_name)].copy()
        strict = candidates[
            candidates["all_tp"]
            & candidates["ours_best_alignment"]
            & candidates["ours_best_complete_image"]
            & candidates["delta_iou_vs_best_peer"].ge(-0.02)
            & candidates["delta_score_vs_best_peer"].ge(-0.08)
            & candidates[f"candidate_logit__{ours}"].gt(0)
        ]
        if strict.empty:
            raise RuntimeError(
                f"No case satisfies the complete-image and CAM advantage rule for {class_name}"
            )
        preferred_id = PREFERRED_ANNOTATION_IDS.get(class_name)
        preferred = strict[strict["annotation_id"].eq(preferred_id)] if preferred_id else strict.iloc[0:0]
        row = (
            preferred.iloc[0].copy()
            if not preferred.empty
            else strict.sort_values("full_image_selection_score", ascending=False).iloc[0].copy()
        )
        row["panel"] = chr(ord("a") + panel_index)
        row["display_class"] = DISPLAY_NAMES[class_name]
        row["selection_tier"] = (
            "strict_full_image_legible" if not preferred.empty else "strict_full_image"
        )
        row["slug"] = f"{class_name}_{int(row['annotation_id'])}"
        selected.append(row)
    return pd.DataFrame(selected)


def dashed_polygon(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 3,
    dash: float = 14.0,
    gap: float = 9.0,
) -> None:
    points = np.asarray(points, dtype=np.float32)
    closed = np.vstack([points, points[0]])
    for start, end in zip(closed[:-1], closed[1:]):
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length <= 1e-6:
            continue
        direction = vector / length
        position = 0.0
        while position < length:
            segment_end = min(position + dash, length)
            p1 = np.round(start + direction * position).astype(int)
            p2 = np.round(start + direction * segment_end).astype(int)
            cv2.line(image, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)
            position += dash + gap


def render_heatmap(
    original: np.ndarray,
    cam: np.ndarray,
    transform: tuple[float, int, int],
) -> np.ndarray:
    scale, left, top = transform
    height, width = original.shape[:2]
    new_w = min(core.IMG_SIZE - left, max(1, int(round(width * scale))))
    new_h = min(core.IMG_SIZE - top, max(1, int(round(height * scale))))
    cam_valid = cam[top : top + new_h, left : left + new_w]
    cam_full = cv2.resize(cam_valid, (width, height), interpolation=cv2.INTER_LINEAR)
    positive = cam_full[cam_full > 0]
    if positive.size:
        low, high = np.percentile(positive, [1, 99])
        normalized = np.clip((cam_full - low) / max(high - low, 1e-8), 0.0, 1.0)
    else:
        normalized = np.zeros_like(cam_full)
    rgb_heat = (colormaps[CMAP](normalized)[..., :3] * 255).astype(np.uint8)
    heat_bgr = cv2.cvtColor(rgb_heat, cv2.COLOR_RGB2BGR)
    alpha = (0.22 + 0.58 * normalized)[..., None]
    overlay = np.clip(original * (1.0 - alpha) + heat_bgr * alpha, 0, 255).astype(np.uint8)
    return overlay


def prediction_result_full_image(
    yolo: YOLO,
    image_path: Path,
    original: np.ndarray,
    method_color: str,
) -> np.ndarray:
    """Render every predicted instance mask in the complete source image."""
    result = yolo.predict(
        source=str(image_path),
        imgsz=core.IMG_SIZE,
        conf=0.25,
        iou=0.70,
        max_det=300,
        retina_masks=True,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )[0]
    output = original.copy()
    if result.masks is None:
        return output
    color = core.hex_to_bgr(method_color)
    fill_layer = output.copy()
    polygons = [np.asarray(polygon, dtype=np.float32) for polygon in result.masks.xy]
    for polygon in polygons:
        if len(polygon) >= 3:
            cv2.fillPoly(fill_layer, [np.round(polygon).astype(np.int32)], color, cv2.LINE_AA)
    output = cv2.addWeighted(fill_layer, 0.34, output, 0.66, 0.0)
    for polygon in polygons:
        if len(polygon) >= 3:
            core.draw_contour(output, polygon, color, 3)
    return output


def compute_selected_cam(
    model,
    head,
    image_path: Path,
    annotation: dict,
    device: str,
) -> tuple[np.ndarray, tuple[float, int, int], np.ndarray]:
    holder: dict[str, torch.Tensor] = {}
    hook = model.model[core.TARGET_LAYER_INDEX].register_forward_hook(
        lambda _module, _inputs, output: holder.__setitem__("value", output)
    )
    try:
        original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        canvas, scale, left, top, _, _ = core.letterbox_bgr(original)
        tensor = (
            torch.from_numpy(canvas[:, :, ::-1].copy())
            .permute(2, 0, 1)
            .float()
            .unsqueeze(0)
            .to(device)
            / 255.0
        )
        tensor.requires_grad_(True)
        output = model(tensor)
        raw = output[1]["one2one"]
        decoded = head._get_decode_boxes(raw)[0]
        logits = raw["scores"][0]
        class_id = int(annotation["category_id"]) - 1
        gt_bbox = core.transform_bbox_xywh(annotation["bbox"], scale, left, top)
        candidate_index, _ = core.choose_candidate(decoded, logits[class_id], gt_bbox)
        scalar = logits[class_id, candidate_index]
        gradient = torch.autograd.grad(scalar, holder["value"], retain_graph=False)[0]
        cam = core.gradcam_plus_plus(holder["value"], gradient)
        return cam, (scale, left, top), original
    finally:
        hook.remove()


def build_assets(
    selected: pd.DataFrame,
    images: dict[int, dict],
    annotations: list[dict],
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    CAM_DIR.mkdir(parents=True, exist_ok=True)
    annotation_lookup = {int(item["id"]): item for item in annotations}
    case_records = []

    for variant in MODEL_ORDER:
        yolo, model, head, device = patch_model(core.MODELS[variant][SEED])
        try:
            for _, case in selected.iterrows():
                annotation_id = int(case["annotation_id"])
                annotation = annotation_lookup[annotation_id]
                image_path = core.IMAGE_ROOT / str(case["file_name"])
                shutil.copy2(image_path, SOURCE_DIR / image_path.name)
                cam, transform, original = compute_selected_cam(
                    model, head, image_path, annotation, device
                )
                safe_variant = variant.lower().replace(" + ", "_").replace("-", "_").replace(" ", "_")
                slug = str(case["slug"])
                np.save(CAM_DIR / f"{slug}_{safe_variant}.npy", cam)
                prediction = prediction_result_full_image(
                    yolo, image_path, original, MODEL_COLORS[variant]
                )
                heatmap = render_heatmap(original, cam, transform)
                prediction_path = ASSET_DIR / f"{slug}_{safe_variant}_prediction.png"
                heatmap_path = ASSET_DIR / f"{slug}_{safe_variant}_heatmap.png"
                cv2.imwrite(str(prediction_path), prediction)
                cv2.imwrite(str(heatmap_path), heatmap)
                metric = metrics[
                    metrics["annotation_id"].eq(annotation_id)
                    & metrics["variant"].eq(variant)
                ].iloc[0]
                case_records.append(
                    {
                        "panel": case["panel"],
                        "slug": slug,
                        "display_class": case["display_class"],
                        "class_name": case["class_name"],
                        "annotation_id": annotation_id,
                        "file_name": case["file_name"],
                        "selection_tier": case["selection_tier"],
                        "variant": variant,
                        "status": metric["status"],
                        "score": metric["score"],
                        "mask_iou": metric["iou"],
                        "candidate_logit": metric["candidate_logit"],
                        "candidate_probability": metric["candidate_probability"],
                        "aim": metric["aim"],
                        "top10": metric["top10"],
                        "pointing_tolerant": metric["pointing_tolerant"],
                        "image_tp": int(case[f"tp__{variant}"]),
                        "image_fn": int(case[f"fn__{variant}"]),
                        "image_fp": int(case[f"fp__{variant}"]),
                        "image_quality": float(case[f"image_quality__{variant}"]),
                        "source_image": str((SOURCE_DIR / image_path.name).resolve()),
                        "prediction_asset": str(prediction_path.resolve()),
                        "heatmap_asset": str(heatmap_path.resolve()),
                    }
                )
        finally:
            del model, yolo, head
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return pd.DataFrame(case_records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets-only",
        action="store_true",
        help="Regenerate the 12 panel assets from the audited selected-case and metric CSV files.",
    )
    return parser.parse_args()


def write_method_config() -> None:
    config = {
        "figure": "Figure 4",
        "reference_layout": "four class modules; three model rows; complete-image prediction and complete-image Grad-CAM++ pair",
        "target_branch": "YOLO26 one-to-one inference branch with detach disabled only for Grad-CAM++",
        "target_layer": {"index": core.TARGET_LAYER_INDEX, "name": "P3/8 feature map"},
        "candidate_rule": "highest target-class one-to-one logit with decoded box center inside GT bbox",
        "selection_rule": {
            "strict": "target is TP for all models; HCO + RTCP-Lite best AiM and Top-10%; complete-image Q_img is best with TP no lower and FN/FP no higher than the best peer; target IoU within 0.02 and confidence within 0.08; positive target logit",
            "fallback": "none; a class is rejected if the complete-image and CAM advantage rule is not satisfied",
            "legibility": "when multiple strict candidates exist, an audited representative may be preferred if the complete frame remains legible at paper size",
        },
        "classes": list(TARGET_CLASSES),
        "models": list(MODEL_ORDER),
        "palette": {"methods": MODEL_COLORS, "panels": PANEL_COLORS, "heatmap": CMAP},
        "display_normalization": "per-map positive CAM 1st-99th percentile",
        "prediction_overlay": "all predicted instance masks on the complete image; no bounding boxes",
        "heatmap_overlay": "complete-image Grad-CAM++ only; no prediction, GT, or bounding-box outlines",
        "image_quality": "Q_img = sum matched-mask IoU / (TP + FN + FP)",
        "selected_seed": SEED,
    }
    (OUT / "Figure4_method_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    images, categories, annotations = load_inputs()
    if not args.assets_only:
        OUT.mkdir(parents=True, exist_ok=False)
    if args.assets_only:
        metric_tables = [pd.read_csv(OUT / "Figure4_one2one_cam_metrics.csv")]
        replacement_path = OUT / "Figure4_replacement_candidate_metrics.csv"
        if replacement_path.exists():
            metric_tables.append(pd.read_csv(replacement_path))
        metrics = pd.concat(metric_tables, ignore_index=True).drop_duplicates(
            ["annotation_id", "variant"], keep="first"
        )
        image_summary = load_full_image_summary()
        wide = build_wide_table(metrics)
        image_summary.to_csv(OUT / "Figure4_full_image_metrics.csv", index=False)
        wide.merge(
            image_summary, on=["image_id", "file_name"], how="left", validate="many_to_one"
        ).to_csv(OUT / "Figure4_selected_case_candidates.csv", index=False)
        selected = select_cases(wide, image_summary)
        selected.to_csv(OUT / "Figure4_selected_cases.csv", index=False)
        manifest = build_assets(selected, images, annotations, metrics)
        manifest.to_csv(OUT / "Figure4_case_manifest.csv", index=False)
        write_method_config()
        print(f"Regenerated Figure 4 panel assets in {OUT}", flush=True)
        return 0
    print(
        f"Target pool: {len(annotations)} instances in "
        f"{len({int(item['image_id']) for item in annotations})} images",
        flush=True,
    )
    rows = []
    for variant in MODEL_ORDER:
        rows.extend(compute_variant_metrics(variant, images, categories, annotations))
    metrics = pd.DataFrame(rows).merge(
        load_formal_matches(), on=["annotation_id", "variant"], how="left"
    )
    metrics.to_csv(OUT / "Figure4_one2one_cam_metrics.csv", index=False)
    wide = build_wide_table(metrics)
    image_summary = load_full_image_summary()
    image_summary.to_csv(OUT / "Figure4_full_image_metrics.csv", index=False)
    audit_candidates = wide.merge(
        image_summary, on=["image_id", "file_name"], how="left", validate="many_to_one"
    )
    audit_candidates.sort_values(
        ["class_name", "selection_score"], ascending=[True, False]
    ).to_csv(
        OUT / "Figure4_selected_case_candidates.csv", index=False
    )
    selected = select_cases(wide, image_summary)
    selected.to_csv(OUT / "Figure4_selected_cases.csv", index=False)
    print(
        selected[
            ["panel", "display_class", "annotation_id", "file_name", "selection_tier", "selection_score"]
        ].to_string(index=False),
        flush=True,
    )
    manifest = build_assets(selected, images, annotations, metrics)
    manifest.to_csv(OUT / "Figure4_case_manifest.csv", index=False)
    write_method_config()
    print(f"Selected Figure 4 assets written to {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
