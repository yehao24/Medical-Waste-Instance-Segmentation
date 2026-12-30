import csv
import io
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .validators import validate_export_bundle, validate_result_payload
from .visualize import build_instance_id_mask, build_instance_mask_image


EXPORT_COLUMNS = [
    "run_id", "source_path", "source_sha256",
    "instance_id", "class_id", "raw_class_name", "canonical_class_name", "zh_name",
    "confidence", "threshold_used", "decision_state",
    "default_route", "resolved_route", "route_zh_name",
    "context_required", "context_answers_json", "context_rule_id",
    "override_rule", "override_reason", "r5_reason", "secondary_warnings_json",
    "x1", "y1", "x2", "y2", "bbox_area", "mask_area", "mask_area_ratio",
    "model_id", "checkpoint_sha256", "threshold_version", "mapping_id", "mapping_sha256",
]


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_native(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _native(item) for key, item in value.items()}
    return value


def detection_to_json(detection):
    item = {
        key: _native(value)
        for key, value in detection.items()
        if key not in {"mask", "color", "conf", "class_name"}
    }
    item["confidence"] = round(float(detection.get("confidence", detection.get("conf", 0.0))), 4)
    item["bbox_xyxy"] = [
        round(float(value), 1)
        for value in np.asarray(detection.get("bbox_xyxy", [0, 0, 0, 0])).flatten()[:4]
    ]
    polygon = detection.get("polygon")
    item["polygon"] = [] if polygon is None else np.round(np.asarray(polygon, dtype=float), 1).tolist()
    item["threshold_used"] = round(float(detection.get("threshold_used", 0.0)), 4)
    item["auto_threshold_used"] = round(float(detection.get("auto_threshold_used", 0.0)), 4)
    item["mask_area_ratio"] = round(float(detection.get("mask_area_ratio", 0.0)), 6)
    item["mask_area"] = int(round(float(detection.get("mask_area", 0))))
    item["bbox_area"] = int(round(float(detection.get("bbox_area", 0))))
    item["instance_id"] = int(detection.get("instance_id", 0))
    item["class_id"] = int(detection.get("class_id", -1))
    for key in ("context_required", "is_high_priority", "is_dangerous", "is_small_object", "is_transparent"):
        if key in item:
            item[key] = bool(item[key])
    return item


def result_to_json_payload(result, export_paths=None):
    payload = {}
    for key, value in result.items():
        if key in {"raw_image", "annotated_image"}:
            continue
        if key == "detections":
            payload[key] = [detection_to_json(item) for item in value]
        elif key == "inference_time_ms":
            payload[key] = round(float(value), 3)
        else:
            payload[key] = _native(value)
    if export_paths:
        payload["export_paths"] = {key: str(value) for key, value in export_paths.items()}
    return payload


def detection_to_csv_row(detection, result):
    bbox = np.asarray(detection.get("bbox_xyxy", [0, 0, 0, 0]), dtype=float).flatten().tolist()[:4]
    bbox += [0.0] * (4 - len(bbox))
    return {
        "run_id": result.get("run_id", ""),
        "source_path": result.get("source_path", ""),
        "source_sha256": result.get("source_sha256") or "",
        "instance_id": int(detection.get("instance_id", 0)),
        "class_id": int(detection.get("class_id", -1)),
        "raw_class_name": detection.get("raw_class_name", ""),
        "canonical_class_name": detection.get("canonical_class_name", ""),
        "zh_name": detection.get("zh_name", ""),
        "confidence": f"{float(detection.get('confidence', detection.get('conf', 0.0))):.4f}",
        "threshold_used": f"{float(detection.get('threshold_used', 0.0)):.4f}",
        "decision_state": detection.get("decision_state", ""),
        "default_route": detection.get("default_route", ""),
        "resolved_route": detection.get("resolved_route", ""),
        "route_zh_name": detection.get("route_zh_name", ""),
        "context_required": bool(detection.get("context_required", False)),
        "context_answers_json": json.dumps(detection.get("context_answers") or {}, ensure_ascii=False, sort_keys=True),
        "context_rule_id": detection.get("context_rule_id") or "",
        "override_rule": detection.get("override_rule") or "",
        "override_reason": detection.get("override_reason") or "",
        "r5_reason": detection.get("r5_reason") or "",
        "secondary_warnings_json": json.dumps(detection.get("secondary_warnings") or [], ensure_ascii=False),
        "x1": f"{bbox[0]:.1f}",
        "y1": f"{bbox[1]:.1f}",
        "x2": f"{bbox[2]:.1f}",
        "y2": f"{bbox[3]:.1f}",
        "bbox_area": int(round(float(detection.get("bbox_area", 0)))),
        "mask_area": int(round(float(detection.get("mask_area", 0)))),
        "mask_area_ratio": f"{float(detection.get('mask_area_ratio', 0.0)):.6f}",
        "model_id": result.get("model_id", ""),
        "checkpoint_sha256": result.get("checkpoint_sha256", ""),
        "threshold_version": result.get("threshold_version", ""),
        "mapping_id": result.get("mapping_id", ""),
        "mapping_sha256": result.get("mapping_sha256", ""),
    }


def _atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return path


def _atomic_write_text(path, text, encoding="utf-8"):
    return _atomic_write_bytes(path, text.encode(encoding))


def write_json_atomic(path, payload):
    return _atomic_write_text(path, json.dumps(_native(payload), ensure_ascii=False, indent=2) + "\n")


def write_csv_records_atomic(path, fieldnames, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return _atomic_write_text(path, "\ufeff" + stream.getvalue())


def _atomic_write_image(path, image):
    path = Path(path)
    extension = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise IOError(f"Failed to encode image: {path}")
    return _atomic_write_bytes(path, encoded.tobytes())


def write_result_csv(path, result):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=EXPORT_COLUMNS)
    writer.writeheader()
    writer.writerows(detection_to_csv_row(item, result) for item in result.get("detections", []))
    return _atomic_write_text(path, "\ufeff" + stream.getvalue())


def write_result_json(path, result, export_paths=None):
    payload = result_to_json_payload(result, export_paths=export_paths)
    validate_result_payload(payload, r5_reason_codes=result.get("r5_reason_codes", []))
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return Path(path), payload


def save_result_images(overlay_path, instance_mask_path, result, mask_preview_path=None):
    annotated = result.get("annotated_image")
    if annotated is None:
        annotated = result.get("raw_image")
    if annotated is None:
        raise ValueError("Result contains no image for overlay export")
    image_shape = result.get("image_shape")
    if not image_shape:
        raise ValueError("Result contains no image_shape")
    detections = result.get("detections", [])
    _atomic_write_image(overlay_path, annotated)
    _atomic_write_image(instance_mask_path, build_instance_id_mask(image_shape, detections))
    if mask_preview_path is not None:
        _atomic_write_image(mask_preview_path, build_instance_mask_image(image_shape, detections))
    return Path(overlay_path), Path(instance_mask_path)


def export_result_bundle(result, overlay_path, instance_mask_path, csv_path, json_path, mask_preview_path=None):
    paths = {
        "overlay": Path(overlay_path),
        "instance_mask": Path(instance_mask_path),
        "csv": Path(csv_path),
        "json": Path(json_path),
    }
    if mask_preview_path is not None:
        paths["mask_preview"] = Path(mask_preview_path)

    validate_result_payload(result_to_json_payload(result), r5_reason_codes=result.get("r5_reason_codes", []))
    save_result_images(
        paths["overlay"],
        paths["instance_mask"],
        result,
        mask_preview_path=paths.get("mask_preview"),
    )
    write_result_csv(paths["csv"], result)
    _, payload = write_result_json(paths["json"], result, export_paths=paths)
    validate_export_bundle(
        paths,
        payload,
        expected_csv_columns=EXPORT_COLUMNS,
        r5_reason_codes=result.get("r5_reason_codes", []),
    )
    return paths


def export_single_result(result, output_root, stem=None):
    output_root = Path(output_root)
    source = Path(str(result.get("source_path", result.get("source", "result"))))
    safe_stem = stem or source.stem or "result"
    name = f"{safe_stem}_{timestamp()}"
    return export_result_bundle(
        result,
        output_root / "images" / f"{name}_overlay.jpg",
        output_root / "masks" / f"{name}_instances.png",
        output_root / "csv" / f"{name}_result.csv",
        output_root / "json" / f"{name}_result.json",
        mask_preview_path=output_root / "masks" / f"{name}_preview.png",
    )


def export_camera_result(result, camera_dir):
    camera_dir = Path(camera_dir)
    name = f"camera_{timestamp()}"
    return export_result_bundle(
        result,
        camera_dir / f"{name}_overlay.jpg",
        camera_dir / f"{name}_instances.png",
        camera_dir / f"{name}_result.csv",
        camera_dir / f"{name}_result.json",
        mask_preview_path=camera_dir / f"{name}_preview.png",
    )
