import json
from copy import deepcopy
from pathlib import Path

from .provenance import file_sha256
from .validators import ValidationError, validate_model_threshold_binding, validate_registry_files


VALID_MODES = {"standard", "high_recall", "custom"}


def ensure_output_dirs(root):
    root = Path(root)
    for rel in [
        "outputs/images",
        "outputs/masks",
        "outputs/csv",
        "outputs/json",
        "outputs/batch",
        "outputs/camera_snapshots",
        "logs",
        "thresholds",
    ]:
        (root / rel).mkdir(parents=True, exist_ok=True)


def ensure_default_configs(root):
    """Backward-compatible name; configuration files are now strict and never auto-created."""
    ensure_output_dirs(root)
    root = Path(root)
    return {
        "model_registry": root / "model_registry.yaml",
        "class_meta": root / "class_meta.json",
        "route_mapping": root / "management_route_mapping_v1.1.json",
    }


def load_json_strict(path):
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"Configuration file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValidationError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"Configuration root must be an object: {path}")
    return data


def load_class_meta(path):
    data = load_json_strict(path)
    if not isinstance(data.get("classes"), dict):
        raise ValidationError("class_meta.json must contain a classes object")
    return data


def load_threshold_config(path):
    data = load_json_strict(path)
    required = {
        "threshold_schema_version", "threshold_version", "status", "bound_model_id",
        "bound_checkpoint_sha256", "predict_floor", "review_threshold", "auto_threshold",
        "default_mode", "threshold_ui_policy", "class_filter_thresholds", "class_auto_thresholds",
    }
    missing = sorted(required - set(data))
    if missing:
        raise ValidationError(f"Threshold profile is missing fields: {missing}")
    if data["default_mode"] not in VALID_MODES:
        raise ValidationError(f"Invalid default threshold mode: {data['default_mode']}")
    if not isinstance(data["class_filter_thresholds"], dict) or not isinstance(data["class_auto_thresholds"], dict):
        raise ValidationError("Class threshold overrides must be objects")
    data["mode"] = data["default_mode"]
    return data


def load_model_registry(path):
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"Model registry not found: {path}")
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValidationError(f"Invalid model registry {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValidationError("model_registry.yaml must contain a models list")
    return data


def resolve_active_model(root, registry_path, mapping_path, release=False):
    root = Path(root)
    registry = load_model_registry(registry_path)
    active = [dict(item) for item in registry["models"] if item.get("active") is True]
    if len(active) != 1:
        raise ValidationError(f"Exactly one active model is required, found {len(active)}")
    entry = active[0]
    required = {
        "model_id", "display_name", "status", "path", "model_type", "imgsz", "experiment_id",
        "seed", "checkpoint_sha256", "dataset_version", "class_signature_sha256", "mapping_id",
        "mapping_sha256", "threshold_profile", "threshold_profile_sha256",
    }
    missing = sorted(required - set(entry))
    if missing:
        raise ValidationError(f"Active model entry is missing fields: {missing}")
    entry["path"] = (root / str(entry["path"])).resolve()
    entry["threshold_path"] = (root / str(entry["threshold_profile"])).resolve()
    entry["mapping_path"] = Path(mapping_path).resolve()
    validate_registry_files(entry)
    threshold_config = load_threshold_config(entry["threshold_path"])
    validate_model_threshold_binding(entry, threshold_config, release=release)
    return entry, threshold_config


def threshold_for_detection(class_name, config):
    mode = config.get("mode", config.get("default_mode", "standard"))
    if mode == "high_recall":
        return float(config["predict_floor"])
    if mode == "custom":
        return float((config.get("class_filter_thresholds") or {}).get(str(class_name), config["review_threshold"]))
    return float(config["review_threshold"])


def auto_threshold_for_detection(class_name, config):
    return float((config.get("class_auto_thresholds") or {}).get(str(class_name), config["auto_threshold"]))


def filter_detections_by_threshold(detections, config):
    kept = []
    review_threshold = float(config["review_threshold"])
    for detection in detections:
        item = dict(detection)
        class_name = item.get("class_name", "")
        filter_threshold = threshold_for_detection(class_name, config)
        auto_threshold = auto_threshold_for_detection(class_name, config)
        confidence = float(item.get("conf", 0.0))
        item["threshold_used"] = filter_threshold
        item["auto_threshold_used"] = auto_threshold
        if confidence < filter_threshold:
            continue
        if confidence < review_threshold:
            item["decision_state"] = "REJECTED"
        elif confidence < auto_threshold:
            item["decision_state"] = "LOW_CONFIDENCE_REVIEW"
        else:
            item["decision_state"] = None
        kept.append(item)
    return kept


def threshold_config_for_mode(config, mode):
    if mode not in VALID_MODES:
        raise ValidationError(f"Invalid threshold mode: {mode}")
    updated = deepcopy(config)
    updated["mode"] = mode
    return updated


def config_file_sha256(path):
    return file_sha256(path)
