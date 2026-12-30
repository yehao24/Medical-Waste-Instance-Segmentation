import json
from pathlib import Path

import cv2
import numpy as np

from .provenance import file_sha256
from .validators import ROUTE_IDS, ValidationError, validate_mapping, validate_model_names


class RouteEngine:
    def __init__(self, mapping_path, class_meta=None):
        self.mapping_path = Path(mapping_path)
        try:
            self.mapping = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValidationError(f"Failed to load route mapping {self.mapping_path}: {exc}") from exc
        validate_mapping(self.mapping, class_meta=class_meta)
        self.mapping_id = self.mapping["mapping_id"]
        self.mapping_sha256 = file_sha256(self.mapping_path)
        self.routes = self.mapping["routes"]
        self.classes = self.mapping["classes"]
        self.aliases = dict(self.mapping.get("aliases") or {})
        self.alias_to_mapping_name = {alias: name for name, alias in self.aliases.items()}
        self.r5_reason_codes = set(self.mapping["r5_reason_codes"])

    def validate_against_model(self, model_names, expected_signature=None):
        return validate_model_names(model_names, self.mapping, expected_signature=expected_signature)

    def enrich_detections(self, detections, threshold_config, image_shape):
        enriched = []
        for detection in detections:
            item = dict(detection)
            raw_name = str(item.get("class_name", ""))
            mapping_name = self.alias_to_mapping_name.get(raw_name, raw_name)
            rule = self.classes.get(mapping_name)
            if rule is None:
                raise ValidationError(f"No route mapping for model class: {raw_name}")
            default_route = rule["default_route"]
            item.update({
                "raw_class_name": raw_name,
                "canonical_class_name": rule["canonical_class_name"],
                "zh_name": rule["zh_name"],
                "confidence": float(item.get("conf", 0.0)),
                "default_route": default_route,
                "resolved_route": default_route,
                "route_zh_name": self.routes[default_route]["zh_name"],
                "context_required": bool(rule["context_required"]),
                "context_answers": {},
                "context_rule_id": rule.get("context_rule_id"),
                "override_rule": None,
                "override_reason": None,
                "r5_reason": rule.get("default_r5_reason") if default_route == "R5" else None,
                "secondary_warnings": [],
                "risk_level": rule.get("risk_level", "medium"),
            })
            preliminary = item.get("decision_state")
            if preliminary not in {"REJECTED", "LOW_CONFIDENCE_REVIEW"}:
                item["decision_state"] = "CONTEXT_REQUIRED" if default_route == "R7" else "AUTO_SUGGESTED"
            self._refresh_derived_fields(item)
            enriched.append(item)
        self.apply_relationship_rules(enriched, image_shape)
        return enriched

    def apply_relationship_rules(self, detections, image_shape):
        syringes = [item for item in detections if item.get("canonical_class_name") == "syringe"]
        needles = [item for item in detections if item.get("canonical_class_name") == "needle"]
        for syringe in syringes:
            if any(self._are_attached(syringe, needle, image_shape) for needle in needles):
                syringe["resolved_route"] = "R2"
                syringe["route_zh_name"] = self.routes["R2"]["zh_name"]
                syringe["override_rule"] = "SYRINGE_WITH_ATTACHED_NEEDLE"
                syringe["override_reason"] = "Detected needle attachment"
                if "INFECTIOUS_POSSIBLE" not in syringe["secondary_warnings"]:
                    syringe["secondary_warnings"].append("INFECTIOUS_POSSIBLE")
                self._refresh_derived_fields(syringe)
        return detections

    def resolve_context(self, detection, answers):
        rule_id = detection.get("context_rule_id")
        if rule_id not in {"COVID_BUFFER_CONTEXT_V1", "INFUSION_BAG_CONTEXT_V1", "PLASTIC_BOTTLE_CONTEXT_V1"}:
            raise ValidationError("Selected detection does not support context resolution")
        answers = {str(key): bool(value) for key, value in dict(answers or {}).items()}
        route = "R7"
        r5_reason = None
        if rule_id == "COVID_BUFFER_CONTEXT_V1":
            if answers.get("hazardous_chemical"):
                route = "R4"
            elif answers.get("patient_sample_contact"):
                route = "R1"
            elif answers.get("clean_empty"):
                route = "R0"
        elif rule_id == "INFUSION_BAG_CONTEXT_V1":
            if answers.get("radioactive_drug"):
                route, r5_reason = "R5", "RADIOACTIVE"
            elif answers.get("controlled_drug"):
                route, r5_reason = "R5", "CONTROLLED_DRUG"
            elif answers.get("other_special_regulation"):
                route, r5_reason = "R5", "OTHER_SPECIAL_REGULATION"
            elif answers.get("cytotoxic_drug"):
                route = "R3"
            elif answers.get("infectious_area") or answers.get("biological_contamination"):
                route = "R1"
            elif answers.get("ordinary_uncontaminated"):
                route = "R0"
        elif rule_id == "PLASTIC_BOTTLE_CONTEXT_V1":
            if answers.get("hazardous_chemical_residue"):
                route = "R4"
            elif answers.get("pharmaceutical_residue"):
                route = "R3"
            elif answers.get("biological_contamination"):
                route = "R1"
            elif answers.get("clean_empty"):
                route = "R0"

        detection["context_answers"] = answers
        detection["resolved_route"] = route
        detection["route_zh_name"] = self.routes[route]["zh_name"]
        detection["r5_reason"] = r5_reason
        if detection.get("decision_state") not in {"REJECTED", "LOW_CONFIDENCE_REVIEW"}:
            detection["decision_state"] = "CONTEXT_RESOLVED" if route != "R7" else "CONTEXT_REQUIRED"
        self._refresh_derived_fields(detection)
        return detection

    def operator_override(self, detection, route, reason):
        route = str(route)
        reason = str(reason).strip()
        if route not in ROUTE_IDS:
            raise ValidationError(f"Invalid override route: {route}")
        if not reason:
            raise ValidationError("Operator override requires a reason")
        detection["resolved_route"] = route
        detection["route_zh_name"] = self.routes[route]["zh_name"]
        detection["override_rule"] = "OPERATOR_OVERRIDE"
        detection["override_reason"] = reason
        detection["decision_state"] = "OPERATOR_OVERRIDDEN"
        if route != "R5":
            detection["r5_reason"] = None
        elif detection.get("r5_reason") not in self.r5_reason_codes:
            detection["r5_reason"] = "OTHER_SPECIAL_REGULATION"
        self._refresh_derived_fields(detection)
        return detection

    def summarize(self, detections):
        class_counts = {}
        default_counts = {route: 0 for route in sorted(ROUTE_IDS)}
        resolved_counts = {route: 0 for route in sorted(ROUTE_IDS)}
        for item in detections:
            name = item.get("raw_class_name", item.get("class_name", ""))
            class_counts[name] = class_counts.get(name, 0) + 1
            default_counts[item["default_route"]] += 1
            resolved_counts[item["resolved_route"]] += 1
        return {
            "total_instances": len(detections),
            "class_counts": class_counts,
            "route_counts_default": default_counts,
            "route_counts_resolved": resolved_counts,
            "high_priority_count": sum(bool(item.get("is_high_priority")) for item in detections),
            "low_confidence_review_count": sum(item.get("decision_state") == "LOW_CONFIDENCE_REVIEW" for item in detections),
            "context_required_count": sum(item.get("decision_state") == "CONTEXT_REQUIRED" for item in detections),
            "operator_override_count": sum(item.get("decision_state") == "OPERATOR_OVERRIDDEN" for item in detections),
        }

    def _refresh_derived_fields(self, item):
        item["route_zh_name"] = self.routes[item["resolved_route"]]["zh_name"]
        item["is_high_priority"] = item["resolved_route"] in {"R2", "R4", "R5"} or bool(item.get("secondary_warnings"))
        item["is_dangerous"] = bool(item["is_high_priority"])

    def _are_attached(self, first, second, image_shape):
        first_mask = first.get("mask")
        second_mask = second.get("mask")
        if first_mask is not None and second_mask is not None:
            a = np.asarray(first_mask, dtype=np.uint8)
            b = np.asarray(second_mask, dtype=np.uint8)
            if a.shape == b.shape:
                iterations = int(self.mapping.get("relationship_rules", {}).get("mask_contact_dilation_iterations", 2))
                dilated = cv2.dilate(a, np.ones((3, 3), dtype=np.uint8), iterations=max(1, iterations))
                if bool(np.any((dilated > 0) & (b > 0))):
                    return True
        box_a = first.get("bbox_xyxy")
        box_b = second.get("bbox_xyxy")
        if not box_a or not box_b:
            return False
        ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
        bx1, by1, bx2, by2 = [float(v) for v in box_b]
        dx = max(ax1 - bx2, bx1 - ax2, 0.0)
        dy = max(ay1 - by2, by1 - ay2, 0.0)
        diagonal = max(1.0, float(np.hypot(image_shape[0], image_shape[1])))
        distance_ratio = float(np.hypot(dx, dy)) / diagonal
        limit = float(self.mapping.get("relationship_rules", {}).get("syringe_needle_max_distance_ratio", 0.015))
        return distance_ratio <= limit
