from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from config import IMAGE_EXTENSIONS, OUTPUT_BATCH_DIR
from engines.yolo26_engine import YOLO26SegEngine
from utils.export_utils import (
    export_result_bundle,
    timestamp,
    write_csv_records_atomic,
    write_json_atomic,
)
from utils.provenance import file_sha256, new_run_id, safe_output_id, utc_now_iso


class ModelLoadWorker(QThread):
    loaded = pyqtSignal(object, str)
    error = pyqtSignal(str)

    def __init__(self, model_entry, threshold_config, class_meta_path, mapping_path, logger=None, parent=None):
        super().__init__(parent)
        self.model_entry = dict(model_entry)
        self.threshold_config = dict(threshold_config)
        self.class_meta_path = class_meta_path
        self.mapping_path = mapping_path
        self.logger = logger

    def run(self):
        try:
            engine = YOLO26SegEngine(
                model_entry=self.model_entry,
                threshold_config=self.threshold_config,
                class_meta_path=self.class_meta_path,
                mapping_path=self.mapping_path,
                logger=self.logger,
            )
            self.loaded.emit(
                engine,
                f"模型已加载并通过 37 类校验：{self.model_entry['display_name']}（{engine.device_text()}）",
            )
        except Exception as exc:
            if self.logger:
                self.logger.exception("Model loading failed")
            self.error.emit(str(exc))


class ImageInferenceWorker(QThread):
    result_ready = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, engine, image_path, threshold_config, visual_options, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.image_path = image_path
        self.threshold_config = threshold_config
        self.visual_options = visual_options

    def run(self):
        try:
            result = self.engine.predict_image(
                self.image_path,
                threshold_config=self.threshold_config,
                visual_options=self.visual_options,
            )
            self.result_ready.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


class BatchInferenceWorker(QThread):
    progress = pyqtSignal(int, str)
    item_ready = pyqtSignal(dict)
    finished_with_summary = pyqtSignal(dict)
    error = pyqtSignal(str)

    SUMMARY_FIELDS = [
        "batch_run_id", "sequence", "input_relative_path", "source_sha256", "output_id",
        "status", "error_stage", "error_type", "error_message", "json", "csv",
        "overlay", "instance_mask", "total_instances",
    ]

    def __init__(self, engine, folder_path, threshold_config, visual_options, parent=None, output_root=None):
        super().__init__(parent)
        self.engine = engine
        self.folder_path = Path(folder_path).resolve()
        self.threshold_config = dict(threshold_config)
        self.visual_options = dict(visual_options)
        self.output_root = (Path(output_root) if output_root else OUTPUT_BATCH_DIR).resolve()
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def _discover_images(self):
        images = [
            path for path in self.folder_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        return sorted(images, key=lambda path: path.relative_to(self.folder_path).as_posix().casefold())

    def run(self):
        batch_run_id = new_run_id("batch")
        started_at = utc_now_iso()
        batch_dir = self.output_root / f"{batch_run_id}_{timestamp()}"
        overlay_dir = batch_dir / "overlay_images"
        mask_dir = batch_dir / "instance_masks"
        preview_dir = batch_dir / "mask_previews"
        csv_dir = batch_dir / "csv"
        json_dir = batch_dir / "json"
        manifest_path = batch_dir / "run_manifest.json"
        summary_csv = batch_dir / "batch_summary.csv"
        summary_json = batch_dir / "batch_summary.json"
        batch_dir.mkdir(parents=True, exist_ok=True)

        try:
            images = self._discover_images()
            rows = []
            for sequence, image_path in enumerate(images, start=1):
                relative_path = image_path.relative_to(self.folder_path).as_posix()
                try:
                    source_hash = file_sha256(image_path)
                    output_id = safe_output_id(sequence, relative_path, source_hash)
                    preflight_error = None
                except Exception as exc:
                    source_hash = None
                    output_id = safe_output_id(sequence, relative_path, "unreadable")
                    preflight_error = exc
                rows.append({
                    "batch_run_id": batch_run_id,
                    "sequence": sequence,
                    "input_relative_path": relative_path,
                    "source_path": str(image_path),
                    "source_sha256": source_hash,
                    "output_id": output_id,
                    "status": "pending",
                    "error_stage": "",
                    "error_type": "",
                    "error_message": "",
                    "_preflight_error": preflight_error,
                })

            manifest = self._manifest_payload(batch_run_id, started_at, "running", rows)
            write_json_atomic(manifest_path, manifest)
            total = len(rows)
            if total == 0:
                summary = self._finish_summary(
                    batch_run_id, started_at, "completed", rows, batch_dir, manifest_path, summary_csv, summary_json
                )
                self.finished_with_summary.emit(summary)
                return

            for index, row in enumerate(rows, start=1):
                if self._stop_requested:
                    for pending in rows[index - 1:]:
                        if pending["status"] == "pending":
                            pending["status"] = "stopped"
                    break

                self.progress.emit(int(index * 100 / total), row["input_relative_path"])
                preflight_error = row.pop("_preflight_error", None)
                if preflight_error is not None:
                    self._mark_failed(row, "preflight", preflight_error)
                    self.error.emit(f"{row['input_relative_path']}: {row['error_message']}")
                    continue

                image_path = Path(row["source_path"])
                try:
                    result = self.engine.predict_image(
                        image_path,
                        threshold_config=self.threshold_config,
                        visual_options=self.visual_options,
                    )
                    result["batch_run_id"] = batch_run_id
                    result["source_relative_path"] = row["input_relative_path"]
                except Exception as exc:
                    self._mark_failed(row, "inference", exc)
                    self.error.emit(f"{row['input_relative_path']}: {exc}")
                    continue

                output_id = row["output_id"]
                try:
                    paths = export_result_bundle(
                        result,
                        overlay_dir / f"{output_id}_overlay.jpg",
                        mask_dir / f"{output_id}_instances.png",
                        csv_dir / f"{output_id}_result.csv",
                        json_dir / f"{output_id}_result.json",
                        mask_preview_path=preview_dir / f"{output_id}_preview.png",
                    )
                    row.update({
                        "status": "completed",
                        "json": str(paths["json"]),
                        "csv": str(paths["csv"]),
                        "overlay": str(paths["overlay"]),
                        "instance_mask": str(paths["instance_mask"]),
                        "total_instances": result["summary"]["total_instances"],
                    })
                    self.item_ready.emit(result)
                except Exception as exc:
                    self._mark_failed(row, "export", exc)
                    self.error.emit(f"{row['input_relative_path']}: {exc}")

            status = "stopped" if any(row["status"] == "stopped" for row in rows) else (
                "completed_with_failures" if any(row["status"] == "failed" for row in rows) else "completed"
            )
            summary = self._finish_summary(
                batch_run_id, started_at, status, rows, batch_dir, manifest_path, summary_csv, summary_json
            )
            self.finished_with_summary.emit(summary)
        except Exception as exc:
            self.error.emit(str(exc))

    @staticmethod
    def _mark_failed(row, stage, exc):
        row.update({
            "status": "failed",
            "error_stage": stage,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        })

    def _manifest_payload(self, run_id, started_at, status, rows, ended_at=None):
        return {
            "run_id": run_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "status": status,
            "input_root": str(self.folder_path),
            "model_id": self.engine.model_entry.get("model_id"),
            "checkpoint_sha256": self.engine.model_entry.get("checkpoint_sha256"),
            "threshold_version": self.threshold_config.get("threshold_version"),
            "mapping_id": self.engine.route_engine.mapping_id,
            "items": [
                {key: value for key, value in row.items() if not key.startswith("_")}
                for row in rows
            ],
        }

    def _finish_summary(self, run_id, started_at, status, rows, batch_dir, manifest_path, summary_csv, summary_json):
        ended_at = utc_now_iso()
        clean_rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in rows]
        write_json_atomic(manifest_path, self._manifest_payload(run_id, started_at, status, rows, ended_at=ended_at))
        write_csv_records_atomic(summary_csv, self.SUMMARY_FIELDS, clean_rows)
        summary = {
            "run_id": run_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "status": status,
            "total": len(rows),
            "completed": sum(row["status"] == "completed" for row in rows),
            "failed": sum(row["status"] == "failed" for row in rows),
            "stopped": sum(row["status"] == "stopped" for row in rows),
            "model_id": self.engine.model_entry.get("model_id"),
            "checkpoint_sha256": self.engine.model_entry.get("checkpoint_sha256"),
            "threshold_version": self.threshold_config.get("threshold_version"),
            "mapping_id": self.engine.route_engine.mapping_id,
            "batch_dir": str(batch_dir),
            "manifest": str(manifest_path),
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "items": clean_rows,
        }
        write_json_atomic(summary_json, summary)
        return summary
