"""Shared geometry, matching paths and Grad-CAM++ operations for manuscript Figure 5."""

from __future__ import annotations

import gc

import json

import math

import os

from collections import defaultdict

from pathlib import Path

import cv2

import numpy as np

import pandas as pd

import torch

from matplotlib import colormaps

ROOT = Path(os.environ["MEDBIN_ROOT"]).resolve()

IMAGE_ROOT = ROOT / "data1" / "yolo_seg_repair" / "images" / "test"

COCO_PATH = (
    ROOT
    / "result"
    / "repair"
    / "medical_waste_formal_eval_m1_v1"
    / "yolo_b03_a01_a05"
    / "ground_truth"
    / "instances_test.json"
)

IMG_SIZE = 1024

TARGET_LAYER_INDEX = 16

MODEL_COLORS = {
    "Baseline": "#0072B2",
    "HCO": "#E69F00",
    "HCO + RTCP-Lite": "#009E73",
}

def seed_run_path(variant: str, seed: int) -> Path:
    if variant == "Baseline":
        base = "yolo26m_seg_1024_b03_repair_grouped_v1"
    elif variant == "HCO":
        base = "yolo26m_seg_1024_a01_repair_grouped_hard_oversample_v1"
    elif variant == "HCO + RTCP-Lite":
        base = "yolo26m_seg_1024_a05_1_repair_grouped_small_danger_cp_lite_v1"
    else:
        raise KeyError(variant)
    if seed != 2026:
        base = f"{base}_seed{seed}"
    return ROOT / "result" / "repair" / base

MODELS = {
    variant: {
        seed: seed_run_path(variant, seed) / "weights" / "best.pt"
        for seed in (2026, 2027, 2028)
    }
    for variant in MODEL_COLORS
}

def formal_matches_path(variant: str, seed: int = 2028) -> Path:
    run = seed_run_path(variant, seed)
    if variant == "Baseline":
        exp = f"B03_seed{seed}" if seed != 2026 else "B03"
    elif variant == "HCO":
        exp = f"A01_seed{seed}" if seed != 2026 else "A01"
    else:
        exp = f"A05-1_seed{seed}" if seed != 2026 else "A05-1"
    if seed == 2026:
        return (
            ROOT
            / "result"
            / "repair"
            / "medical_waste_formal_eval_m1_v1"
            / "yolo_b03_a01_a05"
            / "experiments"
            / exp
            / "test"
            / "fixed_threshold_matches.csv"
        )
    return (
        run
        / "formal_eval_m1_protocol"
        / "experiments"
        / exp
        / "test"
        / "fixed_threshold_matches.csv"
    )

def letterbox_bgr(image: np.ndarray) -> tuple[np.ndarray, float, int, int, int, int]:
    h, w = image.shape[:2]
    scale = min(IMG_SIZE / w, IMG_SIZE / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    left = (IMG_SIZE - new_w) // 2
    top = (IMG_SIZE - new_h) // 2
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, scale, left, top, new_w, new_h

def transform_bbox_xywh(bbox: list[float], scale: float, left: int, top: int) -> np.ndarray:
    x, y, w, h = map(float, bbox)
    return np.asarray(
        [x * scale + left, y * scale + top, (x + w) * scale + left, (y + h) * scale + top],
        dtype=np.float32,
    )

def annotation_mask_canvas(annotation: dict, scale: float, left: int, top: int) -> np.ndarray:
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    segmentation = annotation.get("segmentation", [])
    if not isinstance(segmentation, list):
        raise ValueError(f"Unsupported segmentation type for annotation {annotation['id']}")
    for polygon in segmentation:
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        points[:, 0] = points[:, 0] * scale + left
        points[:, 1] = points[:, 1] * scale + top
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask

def choose_candidate(
    decoded_boxes: torch.Tensor,
    class_logits: torch.Tensor,
    bbox_xyxy: np.ndarray,
) -> tuple[int, str]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = (decoded_boxes[0] + decoded_boxes[2]) / 2
    cy = (decoded_boxes[1] + decoded_boxes[3]) / 2
    inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
    if bool(inside.any()):
        candidates = torch.where(inside)[0]
        index = int(candidates[torch.argmax(class_logits[candidates])].item())
        return index, "center-in-gt-bbox"

    bx1, by1, bx2, by2 = decoded_boxes
    ix1 = torch.maximum(bx1, torch.tensor(x1, device=decoded_boxes.device))
    iy1 = torch.maximum(by1, torch.tensor(y1, device=decoded_boxes.device))
    ix2 = torch.minimum(bx2, torch.tensor(x2, device=decoded_boxes.device))
    iy2 = torch.minimum(by2, torch.tensor(y2, device=decoded_boxes.device))
    inter = torch.clamp(ix2 - ix1, min=0) * torch.clamp(iy2 - iy1, min=0)
    box_area = torch.clamp(bx2 - bx1, min=0) * torch.clamp(by2 - by1, min=0)
    gt_area = max((x2 - x1) * (y2 - y1), 1e-6)
    iou = inter / (box_area + gt_area - inter + 1e-6)
    return int(torch.argmax(iou).item()), "max-box-iou-fallback"

def gradcam_plus_plus(activation: torch.Tensor, gradient: torch.Tensor) -> np.ndarray:
    activ = activation.detach()[0].float()
    grad = gradient.detach()[0].float()
    grad2 = grad.pow(2)
    grad3 = grad2 * grad
    denominator = 2.0 * grad2 + (activ * grad3).sum(dim=(1, 2), keepdim=True)
    alpha = grad2 / (denominator + 1e-8)
    weights = (alpha * torch.relu(grad)).sum(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * activ).sum(dim=0))
    cam = torch.nn.functional.interpolate(
        cam[None, None], size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False
    )[0, 0]
    return cam.detach().cpu().numpy().astype(np.float32)

def cam_metrics(cam: np.ndarray, gt_mask: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    hmap = np.clip(cam.astype(np.float64), 0.0, None)
    hmap[valid_mask == 0] = 0.0
    total = float(hmap.sum())
    if total <= 1e-12:
        return {
            "aim": 0.0,
            "top10": 0.0,
            "pointing_exact": 0.0,
            "pointing_tolerant": 0.0,
        }

    aim = float(hmap[gt_mask > 0].sum() / total)
    valid_values = hmap[valid_mask > 0]
    k = max(1, int(round(valid_values.size * 0.10)))
    threshold_index = valid_values.size - k
    top_indices = np.argpartition(valid_values, threshold_index)[threshold_index:]
    valid_flat_indices = np.flatnonzero(valid_mask.ravel() > 0)
    chosen_flat = valid_flat_indices[top_indices]
    top10 = float((gt_mask.ravel()[chosen_flat] > 0).mean())

    peak_flat = int(np.argmax(hmap))
    py, px = np.unravel_index(peak_flat, hmap.shape)
    pointing_exact = float(gt_mask[py, px] > 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    tolerant_mask = cv2.dilate(gt_mask.astype(np.uint8), kernel)
    pointing_tolerant = float(tolerant_mask[py, px] > 0)
    return {
        "aim": aim,
        "top10": top10,
        "pointing_exact": pointing_exact,
        "pointing_tolerant": pointing_tolerant,
    }

def draw_contour(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    cv2.polylines(image, [np.round(points).astype(np.int32)], True, color, thickness, cv2.LINE_AA)

def hex_to_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return blue, green, red
