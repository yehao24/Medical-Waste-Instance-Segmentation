import math

import cv2
import numpy as np


def color_for_instance(instance_id, class_id=0):
    seed = int(instance_id) * 97 + int(class_id) * 53
    return (
        int((37 * seed + 40) % 215 + 20),
        int((17 * seed + 80) % 215 + 20),
        int((29 * seed + 120) % 215 + 20),
    )


def mask_to_bool(mask, image_shape):
    h, w = image_shape[:2]
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr.squeeze()
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return arr.astype(bool)


def build_instance_mask_image(image_shape, detections):
    h, w = image_shape[:2]
    mask_image = np.zeros((h, w, 3), dtype=np.uint8)
    ordered = sorted(detections, key=lambda d: float(d.get("conf", 0.0)))
    for detection in ordered:
        mask = detection.get("mask")
        if mask is None:
            continue
        bool_mask = mask_to_bool(mask, (h, w, 3))
        color = detection.get("color")
        if color is None:
            color = color_for_instance(
                detection.get("instance_id", 0),
                detection.get("class_id", 0),
            )
        mask_image[bool_mask] = tuple(int(c) for c in color)
    return mask_image


def build_instance_id_mask(image_shape, detections):
    """Build a lossless uint16 mask whose pixel value is the exported instance ID."""
    h, w = image_shape[:2]
    id_mask = np.zeros((h, w), dtype=np.uint16)
    ordered = sorted(detections, key=lambda d: float(d.get("confidence", d.get("conf", 0.0))))
    for detection in ordered:
        mask = detection.get("mask")
        if mask is None:
            continue
        instance_id = int(detection.get("instance_id", 0))
        if not 0 < instance_id <= np.iinfo(np.uint16).max:
            raise ValueError(f"instance_id is outside uint16 range: {instance_id}")
        id_mask[mask_to_bool(mask, (h, w, 3))] = instance_id
    return id_mask


def polygon_to_int_array(polygon):
    if polygon is None:
        return None
    arr = np.asarray(polygon, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != 2:
        return None
    return np.round(arr).astype(np.int32)


def draw_segmentation_overlay(
    image_bgr,
    detections,
    alpha=0.45,
    show_mask=True,
    show_contour=True,
    show_bbox=True,
    show_label=True,
    show_conf=True,
):
    if image_bgr is None:
        raise ValueError("image_bgr is None")

    output = image_bgr.copy()
    if show_mask and detections:
        mask_image = build_instance_mask_image(image_bgr.shape, detections)
        mask_pixels = mask_image.any(axis=2)
        blended = cv2.addWeighted(image_bgr, 1.0 - float(alpha), mask_image, float(alpha), 0)
        output[mask_pixels] = blended[mask_pixels]

    for detection in detections:
        color = detection.get("color") or color_for_instance(
            detection.get("instance_id", 0),
            detection.get("class_id", 0),
        )
        color = tuple(int(c) for c in color)
        polygon = polygon_to_int_array(detection.get("polygon"))
        if show_contour and polygon is not None:
            cv2.polylines(output, [polygon], isClosed=True, color=color, thickness=2)

        bbox = detection.get("bbox_xyxy")
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
            if show_bbox:
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            if show_label:
                label = str(detection.get("raw_class_name", detection.get("class_name", "object")))
                if show_conf:
                    conf = float(detection.get("confidence", detection.get("conf", 0.0)))
                    label = f"{label} {conf:.2f}"
                route = detection.get("resolved_route")
                if route:
                    label = f"{label} [{route}]"
                draw_label(output, label, x1, y1, color)
    return output


def draw_label(image, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, min(int(x), image.shape[1] - 1))
    if x + tw + 6 >= image.shape[1]:
        x = max(0, image.shape[1] - tw - 7)
    y_top = max(0, y - th - baseline - 4)
    x2 = min(image.shape[1] - 1, x + tw + 6)
    y2 = min(image.shape[0] - 1, y_top + th + baseline + 6)
    cv2.rectangle(image, (x, y_top), (x2, y2), color, -1)
    text_y = y2 - baseline - 3
    brightness = math.sqrt(0.299 * color[2] ** 2 + 0.587 * color[1] ** 2 + 0.114 * color[0] ** 2)
    text_color = (0, 0, 0) if brightness > 150 else (255, 255, 255)
    cv2.putText(image, text, (x + 3, text_y), font, scale, text_color, thickness, cv2.LINE_AA)
