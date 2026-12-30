import csv
import json
from collections import Counter
from pathlib import Path

import cv2

from .provenance import class_signature_sha256, file_sha256


ROUTE_IDS = {f"R{i}" for i in range(8)}
DECISION_STATES = {
    "AUTO_SUGGESTED",
    "LOW_CONFIDENCE_REVIEW",
    "CONTEXT_REQUIRED",
    "CONTEXT_RESOLVED",
    "OPERATOR_OVERRIDDEN",
    "REJECTED",
}
EXPECTED_ROUTE_COUNTS = {"R0": 3, "R1": 14, "R2": 7, "R3": 3, "R4": 1, "R5": 1, "R6": 5, "R7": 3}
EXPECTED_R7 = {"covid_buffer", "medical_infusion_bag", "plastic_medical_bottle"}


class ValidationError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise ValidationError(message)


def validate_mapping(mapping, class_meta=None):
    _require(isinstance(mapping, dict), "Mapping root must be an object")
    classes = mapping.get("classes")
    class_order = mapping.get("class_order")
    routes = mapping.get("routes")
    _require(isinstance(classes, dict) and len(classes) == 37, "Mapping must contain exactly 37 classes")
    _require(isinstance(class_order, list) and len(class_order) == 37, "class_order must contain 37 entries")
    _require(len(set(class_order)) == 37 and set(class_order) == set(classes), "class_order and classes must match")
    _require(isinstance(routes, dict) and set(routes) == ROUTE_IDS, "Routes must be exactly R0-R7")

    counts = Counter(item.get("default_route") for item in classes.values())
    _require(dict(sorted(counts.items())) == EXPECTED_ROUTE_COUNTS, f"Unexpected route distribution: {dict(counts)}")
    r7 = {name for name, item in classes.items() if item.get("default_route") == "R7"}
    _require(r7 == EXPECTED_R7, f"R7 classes must be {sorted(EXPECTED_R7)}")
    for name, item in classes.items():
        _require(item.get("raw_class_name") == name, f"raw_class_name mismatch for {name}")
        _require(item.get("default_route") in ROUTE_IDS, f"Invalid default route for {name}")
        _require(bool(item.get("context_required")) == (name in EXPECTED_R7), f"context_required mismatch for {name}")

    if class_meta is not None:
        meta_classes = class_meta.get("classes") if isinstance(class_meta, dict) else None
        _require(isinstance(meta_classes, dict) and set(meta_classes) == set(classes), "class_meta must cover the same 37 classes")
        pending = [name for name, item in meta_classes.items() if not item.get("zh_name") or item.get("zh_name") == "待补充"]
        _require(not pending, f"Missing Chinese names: {pending}")
    return True


def validate_model_names(model_names, mapping, expected_signature=None):
    names = list(model_names)
    expected = list(mapping.get("class_order", []))
    aliases = dict(mapping.get("aliases") or {})
    normalized_expected = [aliases.get(name, name) for name in expected]
    normalized_names = [aliases.get(name, name) for name in names]
    _require(
        normalized_names == normalized_expected,
        "Model class names/order do not match the frozen 37-class mapping after applying declared aliases",
    )
    signature = class_signature_sha256(names)
    if expected_signature:
        _require(signature == expected_signature, "Model class signature SHA-256 mismatch")
    return signature


def validate_model_threshold_binding(model_entry, threshold_config, release=False):
    _require(model_entry.get("active") is True, "The selected model is not active")
    _require(model_entry.get("model_type") == "yolo26-seg", "Only YOLOv26-seg is supported")
    _require(threshold_config.get("bound_model_id") == model_entry.get("model_id"), "Threshold model_id binding mismatch")
    _require(
        threshold_config.get("bound_checkpoint_sha256") == model_entry.get("checkpoint_sha256"),
        "Threshold checkpoint SHA-256 binding mismatch",
    )
    policy = threshold_config.get("threshold_ui_policy")
    _require(policy in {"locked", "selectable"}, "threshold_ui_policy must be locked or selectable")
    for key in ("predict_floor", "review_threshold", "auto_threshold"):
        value = threshold_config.get(key)
        _require(isinstance(value, (int, float)) and 0 <= float(value) <= 1, f"Invalid {key}")
    _require(
        float(threshold_config["predict_floor"]) <= float(threshold_config["review_threshold"]) <= float(threshold_config["auto_threshold"]),
        "Thresholds must satisfy predict_floor <= review_threshold <= auto_threshold",
    )
    if release:
        _require(model_entry.get("status") == "final", "Release mode requires a final model")
        _require(threshold_config.get("status") == "frozen", "Release mode requires frozen thresholds")
    return True


def validate_registry_files(model_entry):
    model_path = Path(model_entry["path"])
    threshold_path = Path(model_entry["threshold_path"])
    mapping_path = Path(model_entry["mapping_path"])
    _require(model_path.is_file(), f"Model file not found: {model_path}")
    _require(threshold_path.is_file(), f"Threshold file not found: {threshold_path}")
    _require(mapping_path.is_file(), f"Mapping file not found: {mapping_path}")
    _require(file_sha256(model_path) == model_entry.get("checkpoint_sha256"), "Checkpoint SHA-256 mismatch")
    _require(file_sha256(threshold_path) == model_entry.get("threshold_profile_sha256"), "Threshold profile SHA-256 mismatch")
    _require(file_sha256(mapping_path) == model_entry.get("mapping_sha256"), "Mapping SHA-256 mismatch")
    return True


def validate_detection_record(record, r5_reason_codes=None):
    required = {
        "instance_id", "class_id", "raw_class_name", "canonical_class_name", "zh_name", "confidence",
        "bbox_xyxy", "bbox_area", "mask_area", "mask_area_ratio", "threshold_used", "decision_state",
        "default_route", "resolved_route", "route_zh_name", "context_required", "context_answers",
        "context_rule_id", "override_rule", "override_reason", "r5_reason", "secondary_warnings",
    }
    missing = sorted(required - set(record))
    _require(not missing, f"Detection is missing fields: {missing}")
    _require(isinstance(record["instance_id"], int) and record["instance_id"] > 0, "instance_id must be a positive integer")
    _require(isinstance(record["class_id"], int) and 0 <= record["class_id"] < 37, "class_id must be in [0, 36]")
    _require(bool(str(record["raw_class_name"]).strip()), "raw_class_name cannot be empty")
    _require(bool(str(record["canonical_class_name"]).strip()), "canonical_class_name cannot be empty")
    _require(bool(str(record["zh_name"]).strip()) and record["zh_name"] != "待补充", "zh_name is incomplete")
    _require(0 <= float(record["confidence"]) <= 1, "confidence must be in [0, 1]")
    _require(0 <= float(record["threshold_used"]) <= 1, "threshold_used must be in [0, 1]")
    _require(isinstance(record["bbox_xyxy"], list) and len(record["bbox_xyxy"]) == 4, "bbox_xyxy must contain four values")
    _require(record["default_route"] in ROUTE_IDS and record["resolved_route"] in ROUTE_IDS, "Invalid route")
    _require(record["decision_state"] in DECISION_STATES, "Invalid decision_state")
    _require(bool(record["context_required"]) == (record["default_route"] == "R7"), "context_required/default_route mismatch")
    if record["decision_state"] == "CONTEXT_REQUIRED":
        _require(record["resolved_route"] == "R7", "CONTEXT_REQUIRED must remain on R7")
    if record["decision_state"] == "CONTEXT_RESOLVED":
        _require(record["context_required"] and record["resolved_route"] != "R7", "Invalid CONTEXT_RESOLVED record")
    if record["resolved_route"] == "R5":
        _require(record.get("r5_reason") in set(r5_reason_codes or []), "R5 requires a valid r5_reason")
    else:
        _require(record.get("r5_reason") is None, "Non-R5 detection must not have r5_reason")
    if record["decision_state"] == "OPERATOR_OVERRIDDEN":
        _require(bool(str(record.get("override_reason", "")).strip()), "Operator override requires a reason")
    return True


def validate_result_payload(payload, r5_reason_codes=None):
    required = {
        "schema_version", "run_id", "created_at", "source_path", "source_sha256", "image_shape",
        "model_id", "checkpoint_sha256", "experiment_id", "seed", "dataset_version", "imgsz", "device",
        "threshold_version", "threshold_profile_sha256", "threshold_mode", "threshold_ui_policy",
        "mapping_id", "mapping_sha256", "scenario_profile", "inference_time_ms", "detections", "summary", "warnings",
    }
    missing = sorted(required - set(payload))
    _require(not missing, f"Result is missing fields: {missing}")
    _require(payload["schema_version"] == "1.1", "Unsupported result schema_version")
    _require(bool(str(payload["run_id"]).strip()), "run_id cannot be empty")
    _require(bool(str(payload["source_path"]).strip()), "source_path cannot be empty")
    _require(isinstance(payload["image_shape"], list) and len(payload["image_shape"]) in {2, 3}, "Invalid image_shape")
    _require(all(int(value) > 0 for value in payload["image_shape"][:2]), "Invalid image dimensions")
    _require(payload["threshold_ui_policy"] in {"locked", "selectable"}, "Invalid threshold_ui_policy")
    for key in ("checkpoint_sha256", "threshold_profile_sha256", "mapping_sha256"):
        _require(isinstance(payload[key], str) and len(payload[key]) == 64, f"Invalid {key}")
    _require(isinstance(payload["detections"], list), "detections must be a list")
    for detection in payload.get("detections", []):
        validate_detection_record(detection, r5_reason_codes=r5_reason_codes)
    instance_ids = [item["instance_id"] for item in payload["detections"]]
    _require(len(instance_ids) == len(set(instance_ids)), "instance_id values must be unique")
    _require(int(payload.get("summary", {}).get("total_instances", -1)) == len(instance_ids), "summary total_instances mismatch")
    return True


def validate_csv_columns(columns, expected_columns):
    missing = [name for name in expected_columns if name not in columns]
    _require(not missing, f"CSV is missing columns: {missing}")
    return True


def validate_export_bundle(paths, payload, expected_csv_columns, r5_reason_codes=None):
    for key in ("overlay", "instance_mask", "csv", "json"):
        _require(Path(paths[key]).is_file(), f"Missing export file: {key}")
    validate_result_payload(payload, r5_reason_codes=r5_reason_codes)
    with Path(paths["json"]).open("r", encoding="utf-8") as stream:
        exported = json.load(stream)
    validate_result_payload(exported, r5_reason_codes=r5_reason_codes)
    with Path(paths["csv"]).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        validate_csv_columns(reader.fieldnames or [], expected_csv_columns)
        rows = list(reader)
    _require(len(rows) == len(payload.get("detections", [])), "CSV detection count mismatch")
    detections_by_id = {str(item["instance_id"]): item for item in payload.get("detections", [])}
    for row in rows:
        detection = detections_by_id.get(row["instance_id"])
        _require(detection is not None, "CSV contains an unknown instance_id")
        for key in ("model_id", "checkpoint_sha256", "threshold_version", "mapping_id", "mapping_sha256"):
            _require(row[key] == str(payload[key]), f"CSV/JSON provenance mismatch: {key}")
        for key in ("raw_class_name", "canonical_class_name", "default_route", "resolved_route", "decision_state"):
            _require(row[key] == str(detection[key]), f"CSV/JSON detection mismatch: {key}")
    mask = cv2.imdecode(__import__("numpy").fromfile(str(paths["instance_mask"]), dtype=__import__("numpy").uint8), cv2.IMREAD_UNCHANGED)
    _require(mask is not None, "Instance mask cannot be decoded")
    _require(list(mask.shape[:2]) == list(payload["image_shape"][:2]), "Instance mask shape mismatch")
    mask_ids = set(int(v) for v in __import__("numpy").unique(mask) if int(v) != 0)
    _require(mask.dtype == __import__("numpy").uint16, "Instance mask must use uint16 IDs")
    detection_ids = {int(item["instance_id"]) for item in payload.get("detections", []) if int(item.get("mask_area", 0)) > 0}
    _require(mask_ids.issubset(detection_ids), "Instance mask contains unknown IDs")
    return True
