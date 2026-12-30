from .provenance import new_run_id, source_sha256, utc_now_iso


SCHEMA_VERSION = "1.1"


def build_result(
    source,
    image_shape,
    raw_image,
    annotated_image,
    inference_time_ms,
    detections,
    summary,
    model_entry,
    threshold_config,
    route_engine,
    device,
    warnings=None,
):
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": new_run_id("infer"),
        "created_at": utc_now_iso(),
        "source": str(source),
        "source_path": str(source),
        "source_relative_path": None,
        "source_sha256": source_sha256(source),
        "image_shape": [int(value) for value in image_shape],
        "raw_image": raw_image,
        "annotated_image": annotated_image,
        "model_id": model_entry.get("model_id"),
        "checkpoint_sha256": model_entry.get("checkpoint_sha256"),
        "experiment_id": model_entry.get("experiment_id"),
        "seed": model_entry.get("seed"),
        "dataset_version": model_entry.get("dataset_version"),
        "imgsz": int(model_entry.get("imgsz", 0)),
        "device": str(device),
        "threshold_version": threshold_config.get("threshold_version"),
        "threshold_profile_sha256": model_entry.get("threshold_profile_sha256"),
        "threshold_mode": threshold_config.get("mode", threshold_config.get("default_mode", "standard")),
        "threshold_ui_policy": threshold_config.get("threshold_ui_policy"),
        "mapping_id": route_engine.mapping_id,
        "mapping_sha256": route_engine.mapping_sha256,
        "scenario_profile": route_engine.mapping.get("scenario_profile"),
        "r5_reason_codes": sorted(route_engine.r5_reason_codes),
        "inference_time_ms": float(inference_time_ms),
        "detections": detections,
        "summary": summary,
        "warnings": list(warnings or []),
    }
