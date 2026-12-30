import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .base_engine import BaseSegEngine
from utils.config_utils import (
    filter_detections_by_threshold,
    load_class_meta,
    threshold_config_for_mode,
)
from utils.image_utils import read_image_bgr
from utils.result_schema import build_result
from utils.route_engine import RouteEngine
from utils.validators import validate_model_threshold_binding
from utils.visualize import color_for_instance, draw_segmentation_overlay, mask_to_bool


class YOLO26SegEngine(BaseSegEngine):
    """Single supported YOLOv26-seg inference engine with frozen model bindings."""

    def __init__(
        self,
        model_entry,
        threshold_config,
        class_meta_path,
        mapping_path,
        device=None,
        logger=None,
    ):
        self.model_entry = dict(model_entry)
        self.model_path = Path(self.model_entry["path"])
        self.imgsz = int(self.model_entry["imgsz"])
        self.threshold_config = dict(threshold_config)
        self.class_meta_path = Path(class_meta_path)
        self.mapping_path = Path(mapping_path)
        self.logger = logger
        self.lock = threading.Lock()

        validate_model_threshold_binding(self.model_entry, self.threshold_config)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model weight not found: {self.model_path}")

        self.class_meta = load_class_meta(self.class_meta_path)
        self.route_engine = RouteEngine(self.mapping_path, class_meta=self.class_meta)

        self._add_project_ultralytics_path()
        try:
            import torch
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError(
                "Failed to import torch/ultralytics. Activate the yolov26 environment "
                "and install the GUI requirements before running inference."
            ) from exc

        self.torch = torch
        self._register_yolov26_compat_modules()
        cuda_available = bool(torch.cuda.is_available())
        self.device = device if device is not None else (0 if cuda_available else "cpu")
        self.half = cuda_available and self.device != "cpu"

        self.model = YOLO(str(self.model_path))
        self.names = self._normalize_names(getattr(self.model, "names", {}))
        ordered_names = [self.names[index] for index in sorted(self.names)]
        self.class_signature_sha256 = self.route_engine.validate_against_model(
            ordered_names,
            expected_signature=self.model_entry.get("class_signature_sha256"),
        )
        if self.logger:
            self.logger.info("Model loaded and validated: %s", self.model_path)
            self.logger.info("Device: %s, half=%s", self.device, self.half)

    @staticmethod
    def _add_project_ultralytics_path():
        root = Path(__file__).resolve().parents[1]
        yolo_config_dir = root / "ultralytics_config"
        yolo_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_dir))
        candidates = [
            root / "ultralytics-main",
            root.parent / "Medical-Waste-Recognition-System" / "ultralytics-main",
        ]
        for path in candidates:
            if path.exists() and str(path) not in sys.path:
                sys.path.insert(0, str(path))

    @staticmethod
    def _register_yolov26_compat_modules():
        try:
            import ultralytics.nn.modules as modules
            import ultralytics.nn.modules.block as block
            import ultralytics.nn.modules.head as head
            import ultralytics.nn.tasks as tasks

            if not hasattr(head, "Segment26"):
                head.Segment26 = head.Segment
            if not hasattr(block, "Proto26"):
                block.Proto26 = block.Proto
            if not hasattr(modules, "Segment26"):
                modules.Segment26 = head.Segment
            if not hasattr(modules, "Proto26"):
                modules.Proto26 = block.Proto
            if not hasattr(tasks, "Segment26"):
                tasks.Segment26 = head.Segment
            if not hasattr(tasks, "Proto26"):
                tasks.Proto26 = block.Proto
        except Exception:
            pass

    @staticmethod
    def _normalize_names(names):
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        if isinstance(names, list):
            return {index: str(value) for index, value in enumerate(names)}
        return {}

    def reload_class_meta(self):
        class_meta = load_class_meta(self.class_meta_path)
        RouteEngine(self.mapping_path, class_meta=class_meta)
        self.class_meta = class_meta

    def device_text(self):
        if self.device == "cpu":
            return "CPU"
        try:
            return self.torch.cuda.get_device_name(int(self.device))
        except Exception:
            return f"CUDA:{self.device}"

    def threshold_for_mode(self, mode):
        return threshold_config_for_mode(self.threshold_config, mode)

    def predict_image(self, image_path, threshold_config=None, visual_options=None):
        image_bgr = read_image_bgr(image_path)
        return self._predict_array(
            image_bgr=image_bgr,
            source=str(Path(image_path).resolve()),
            threshold_config=threshold_config,
            visual_options=visual_options,
        )

    def predict_frame(self, frame_bgr, source="camera", threshold_config=None, visual_options=None):
        if frame_bgr is None:
            raise ValueError("frame_bgr is None")
        return self._predict_array(
            image_bgr=frame_bgr.copy(),
            source=str(source),
            threshold_config=threshold_config,
            visual_options=visual_options,
        )

    def _predict_array(self, image_bgr, source, threshold_config=None, visual_options=None):
        config = dict(threshold_config or self.threshold_config)
        validate_model_threshold_binding(self.model_entry, config)
        visual_options = visual_options or {}
        predict_floor = float(config["predict_floor"])

        start = time.perf_counter()
        with self.lock:
            results = self.model.predict(
                source=image_bgr,
                imgsz=self.imgsz,
                conf=predict_floor,
                retina_masks=True,
                device=self.device,
                half=self.half,
                verbose=False,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        raw_result = results[0] if results else None
        detections = self._extract_detections(raw_result, image_bgr.shape)
        detections = filter_detections_by_threshold(detections, config)
        detections = self.route_engine.enrich_detections(detections, config, image_bgr.shape)
        summary = self.route_engine.summarize(detections)
        annotated = draw_segmentation_overlay(
            image_bgr,
            detections,
            show_mask=bool(visual_options.get("show_mask", True)),
            show_contour=bool(visual_options.get("show_contour", True)),
            show_bbox=bool(visual_options.get("show_bbox", True)),
            show_label=bool(visual_options.get("show_label", True)),
            show_conf=bool(visual_options.get("show_conf", True)),
        )
        standardized = build_result(
            source=source,
            image_shape=image_bgr.shape,
            raw_image=image_bgr,
            annotated_image=annotated,
            inference_time_ms=elapsed_ms,
            detections=detections,
            summary=summary,
            model_entry=self.model_entry,
            threshold_config=config,
            route_engine=self.route_engine,
            device=self.device_text(),
        )
        if self.logger:
            self.logger.info(
                "Inference finished: %s, %.2f ms, %s objects",
                source,
                elapsed_ms,
                summary["total_instances"],
            )
        return standardized

    def _extract_detections(self, result, image_shape):
        if result is None or getattr(result, "boxes", None) is None:
            return []

        boxes = result.boxes
        xyxy = self._to_numpy(getattr(boxes, "xyxy", None))
        confs = self._to_numpy(getattr(boxes, "conf", None))
        classes = self._to_numpy(getattr(boxes, "cls", None))
        if xyxy is None or confs is None or classes is None:
            return []

        masks_data, polygons = self._extract_masks(result, image_shape)
        detections = []
        height, width = image_shape[:2]
        image_area = max(1, int(height) * int(width))

        for index in range(len(xyxy)):
            class_id = int(classes[index])
            if class_id not in self.names:
                raise ValueError(f"Model returned an unknown class ID: {class_id}")
            class_name = self.names[class_id]
            bbox = [float(value) for value in xyxy[index][:4]]
            x1, y1, x2, y2 = bbox
            bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            mask = None
            mask_area = 0
            if masks_data is not None and index < len(masks_data):
                mask = mask_to_bool(masks_data[index], image_shape)
                mask_area = int(mask.sum())
            polygon = []
            if polygons is not None and index < len(polygons) and polygons[index] is not None:
                polygon = np.asarray(polygons[index], dtype=float)

            instance_id = len(detections) + 1
            mapping_name = self.route_engine.alias_to_mapping_name.get(class_name, class_name)
            meta = self.class_meta["classes"][mapping_name]
            detections.append({
                "instance_id": instance_id,
                "class_id": class_id,
                "class_name": class_name,
                "conf": float(confs[index]),
                "bbox_xyxy": bbox,
                "bbox_area": float(bbox_area),
                "mask_area": int(mask_area),
                "mask_area_ratio": float(mask_area) / image_area,
                "polygon": polygon,
                "is_small_object": bool(meta.get("is_small_object", False)),
                "is_transparent": bool(meta.get("is_transparent", False)),
                "display_group": meta.get("display_group"),
                "threshold_used": 0.0,
                "auto_threshold_used": 0.0,
                "mask": mask,
                "color": color_for_instance(instance_id, class_id),
            })
        return detections

    @staticmethod
    def _to_numpy(value):
        if value is None:
            return None
        try:
            if hasattr(value, "detach"):
                value = value.detach()
            if hasattr(value, "cpu"):
                value = value.cpu()
            return value.numpy()
        except Exception:
            try:
                return np.asarray(value)
            except Exception:
                return None

    def _extract_masks(self, result, image_shape):
        masks = getattr(result, "masks", None)
        if masks is None:
            return None, None
        masks_data = self._to_numpy(getattr(masks, "data", None))
        polygons = getattr(masks, "xy", None)
        if masks_data is not None:
            masks_data = [mask_to_bool(mask, image_shape) for mask in masks_data]
        return masks_data, polygons
