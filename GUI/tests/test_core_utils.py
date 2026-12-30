import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build_synthetic_result(source="synthetic", class_name="needle", confidence=0.9):
    from utils.result_schema import build_result
    from utils.route_engine import RouteEngine

    route_engine = RouteEngine(ROOT / "management_route_mapping_v1.1.json")
    mask = np.zeros((12, 16), dtype=bool)
    mask[2:8, 3:11] = True
    detections = route_engine.enrich_detections([{
        "instance_id": 1,
        "class_id": route_engine.mapping["class_order"].index(class_name),
        "class_name": class_name,
        "conf": confidence,
        "bbox_xyxy": [3.0, 2.0, 11.0, 8.0],
        "bbox_area": 48.0,
        "mask_area": int(mask.sum()),
        "mask_area_ratio": float(mask.mean()),
        "polygon": np.array([[3, 2], [11, 2], [11, 8], [3, 8]], dtype=float),
        "is_small_object": True,
        "is_transparent": False,
        "threshold_used": 0.15,
        "auto_threshold_used": 0.25,
        "decision_state": None,
        "mask": mask,
        "color": (10, 20, 30),
    }], {}, (12, 16, 3))
    threshold = {
        "threshold_version": "test_threshold_v1",
        "threshold_profile_sha256": "t" * 64,
        "mode": "standard",
        "default_mode": "standard",
        "threshold_ui_policy": "selectable",
    }
    model = {
        "model_id": "test_model",
        "checkpoint_sha256": "c" * 64,
        "experiment_id": "test_experiment",
        "seed": 2026,
        "dataset_version": "test_dataset",
        "imgsz": 640,
        "threshold_profile_sha256": "t" * 64,
    }
    raw = np.zeros((12, 16, 3), dtype=np.uint8)
    return build_result(
        source=source,
        image_shape=raw.shape,
        raw_image=raw,
        annotated_image=raw.copy(),
        inference_time_ms=12.5,
        detections=detections,
        summary=route_engine.summarize(detections),
        model_entry=model,
        threshold_config=threshold,
        route_engine=route_engine,
        device="CPU",
    )


class ConfigurationContractTests(unittest.TestCase):
    def test_declared_syringe_alias_matches_model_and_preserves_raw_name(self):
        from utils.provenance import class_signature_sha256
        from utils.route_engine import RouteEngine

        engine = RouteEngine(ROOT / "management_route_mapping_v1.1.json")
        model_names = [engine.mapping.get("aliases", {}).get(name, name) for name in engine.mapping["class_order"]]
        signature = class_signature_sha256(model_names)
        self.assertEqual(engine.validate_against_model(model_names, expected_signature=signature), signature)
        detection = engine.enrich_detections([{
            "instance_id": 1, "class_id": 0, "class_name": "syringe", "conf": 0.9,
            "decision_state": None, "secondary_warnings": [],
        }], {}, (10, 10, 3))[0]
        self.assertEqual(detection["raw_class_name"], "syringe")
        self.assertEqual(detection["canonical_class_name"], "syringe")
        self.assertEqual(detection["default_route"], "R1")
        self.assertEqual(engine.alias_to_mapping_name["syringe"], "_syringe")

    def test_strict_config_setup_does_not_invent_missing_files(self):
        from utils.config_utils import ensure_default_configs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = ensure_default_configs(root)
            self.assertFalse(paths["model_registry"].exists())
            self.assertFalse(paths["class_meta"].exists())
            self.assertTrue((root / "outputs" / "batch").is_dir())

    def test_active_model_and_threshold_are_hash_bound(self):
        from utils.config_utils import resolve_active_model

        entry, threshold = resolve_active_model(
            ROOT,
            ROOT / "model_registry.yaml",
            ROOT / "management_route_mapping_v1.1.json",
        )
        self.assertEqual(entry["model_id"], threshold["bound_model_id"])
        self.assertEqual(entry["checkpoint_sha256"], threshold["bound_checkpoint_sha256"])
        self.assertEqual(entry["path"].name, "A05_1_seed2028_best.pt")
        self.assertEqual(entry["status"], "final")
        self.assertEqual(threshold["status"], "frozen")
        self.assertEqual(threshold["threshold_ui_policy"], "locked")

    def test_mapping_has_frozen_37_class_distribution(self):
        from utils.config_utils import load_class_meta
        from utils.route_engine import RouteEngine
        from utils.validators import EXPECTED_ROUTE_COUNTS, EXPECTED_R7, validate_mapping

        meta = load_class_meta(ROOT / "class_meta.json")
        engine = RouteEngine(ROOT / "management_route_mapping_v1.1.json", class_meta=meta)
        self.assertTrue(validate_mapping(engine.mapping, meta))
        counts = {route: 0 for route in EXPECTED_ROUTE_COUNTS}
        for item in engine.classes.values():
            counts[item["default_route"]] += 1
        self.assertEqual(counts, EXPECTED_ROUTE_COUNTS)
        self.assertEqual(
            {name for name, item in engine.classes.items() if item["default_route"] == "R7"},
            EXPECTED_R7,
        )


class ThresholdAndRouteTests(unittest.TestCase):
    def test_threshold_filter_records_model_bound_values(self):
        from utils.config_utils import filter_detections_by_threshold

        config = {
            "mode": "custom",
            "predict_floor": 0.05,
            "review_threshold": 0.15,
            "auto_threshold": 0.25,
            "class_filter_thresholds": {"needle": 0.08},
            "class_auto_thresholds": {"needle": 0.30},
        }
        detections = [
            {"class_name": "needle", "conf": 0.07},
            {"class_name": "needle", "conf": 0.20},
            {"class_name": "gauze", "conf": 0.30},
        ]
        kept = filter_detections_by_threshold(detections, config)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0]["threshold_used"], 0.08)
        self.assertEqual(kept[0]["auto_threshold_used"], 0.30)
        self.assertEqual(kept[0]["decision_state"], "LOW_CONFIDENCE_REVIEW")
        self.assertIsNone(kept[1]["decision_state"])

        high_recall = dict(config, mode="high_recall")
        rejected = filter_detections_by_threshold([{"class_name": "needle", "conf": 0.07}], high_recall)
        self.assertEqual(rejected[0]["decision_state"], "REJECTED")

    def test_three_r7_context_rules_resolve_without_duplicating_gui_logic(self):
        from utils.route_engine import RouteEngine

        engine = RouteEngine(ROOT / "management_route_mapping_v1.1.json")
        cases = [
            ("covid_buffer", {"hazardous_chemical": True}, "R4", None),
            ("medical_infusion_bag", {"radioactive_drug": True}, "R5", "RADIOACTIVE"),
            ("plastic_medical_bottle", {"pharmaceutical_residue": True}, "R3", None),
        ]
        for index, (name, answers, route, reason) in enumerate(cases, start=1):
            detection = engine.enrich_detections([{
                "instance_id": index,
                "class_id": index,
                "class_name": name,
                "conf": 0.9,
                "decision_state": None,
            }], {}, (10, 10, 3))[0]
            self.assertEqual(detection["resolved_route"], "R7")
            engine.resolve_context(detection, answers)
            self.assertEqual(detection["resolved_route"], route)
            self.assertEqual(detection["r5_reason"], reason)
            self.assertEqual(detection["decision_state"], "CONTEXT_RESOLVED")

    def test_syringe_with_attached_needle_uses_sharps_override(self):
        from utils.route_engine import RouteEngine

        engine = RouteEngine(ROOT / "management_route_mapping_v1.1.json")
        syringe_mask = np.zeros((20, 20), dtype=bool)
        needle_mask = np.zeros((20, 20), dtype=bool)
        syringe_mask[5:10, 4:11] = True
        needle_mask[7:8, 11:16] = True
        detections = engine.enrich_detections([
            {"instance_id": 1, "class_id": 0, "class_name": "_syringe", "conf": 0.9,
             "decision_state": None, "mask": syringe_mask, "bbox_xyxy": [4, 5, 11, 10]},
            {"instance_id": 2, "class_id": 23, "class_name": "needle", "conf": 0.9,
             "decision_state": None, "mask": needle_mask, "bbox_xyxy": [11, 7, 16, 8]},
        ], {}, (20, 20, 3))
        self.assertEqual(detections[0]["resolved_route"], "R2")
        self.assertEqual(detections[0]["override_rule"], "SYRINGE_WITH_ATTACHED_NEEDLE")

    def test_operator_override_requires_reason(self):
        from utils.route_engine import RouteEngine
        from utils.validators import ValidationError

        engine = RouteEngine(ROOT / "management_route_mapping_v1.1.json")
        detection = engine.enrich_detections([{
            "instance_id": 1, "class_id": 23, "class_name": "needle", "conf": 0.9, "decision_state": None,
        }], {}, (10, 10, 3))[0]
        with self.assertRaises(ValidationError):
            engine.operator_override(detection, "R1", "")
        engine.operator_override(detection, "R1", "现场确认存在生物污染")
        self.assertEqual(detection["decision_state"], "OPERATOR_OVERRIDDEN")


class ExportContractTests(unittest.TestCase):
    def test_export_bundle_is_complete_auditable_and_machine_readable(self):
        from utils.export_utils import EXPORT_COLUMNS, export_result_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = build_synthetic_result()
            paths = export_result_bundle(
                result,
                root / "overlay.jpg",
                root / "instances.png",
                root / "result.csv",
                root / "result.json",
                mask_preview_path=root / "preview.png",
            )
            for path in paths.values():
                self.assertTrue(Path(path).is_file())
            mask = cv2.imdecode(np.fromfile(str(paths["instance_mask"]), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(mask.dtype, np.uint16)
            self.assertEqual(set(np.unique(mask)), {0, 1})
            payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
            self.assertNotIn("raw_image", payload)
            self.assertEqual(payload["detections"][0]["resolved_route"], "R2")
            with Path(paths["csv"]).open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, EXPORT_COLUMNS)
                row = next(reader)
            self.assertEqual(row["raw_class_name"], "needle")
            self.assertEqual(row["mapping_id"], "management_route_mapping_v1.1_final")

    def test_confidence_ordered_id_mask_prefers_high_confidence(self):
        from utils.visualize import build_instance_id_mask

        low_mask = np.zeros((4, 4), dtype=bool)
        high_mask = np.zeros((4, 4), dtype=bool)
        low_mask[1:3, 1:3] = True
        high_mask[2:4, 2:4] = True
        mask = build_instance_id_mask((4, 4, 3), [
            {"instance_id": 1, "confidence": 0.1, "mask": low_mask},
            {"instance_id": 2, "confidence": 0.9, "mask": high_mask},
        ])
        self.assertEqual(mask[2, 2], 2)
        self.assertEqual(mask[1, 1], 1)


if __name__ == "__main__":
    unittest.main()
