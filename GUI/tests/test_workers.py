import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QCoreApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test_core_utils import build_synthetic_result


class FakeBatchEngine:
    def __init__(self):
        from utils.route_engine import RouteEngine

        self.model_entry = {"model_id": "fake_model", "checkpoint_sha256": "f" * 64}
        self.route_engine = RouteEngine(ROOT / "management_route_mapping_v1.1.json")

    def predict_image(self, image_path, **_kwargs):
        if "bad" in Path(image_path).name:
            raise ValueError("synthetic bad image")
        return build_synthetic_result(source=str(Path(image_path).resolve()))


class FakeCapture:
    def __init__(self, frames=None, opened=True):
        self.frames = list(frames or [])
        self.opened = opened
        self.released = False

    def factory(self, _index):
        return self

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return self.frames.pop(0)

    def release(self):
        self.released = True


class FakeCameraEngine:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def predict_frame(self, frame, source, **_kwargs):
        self.calls.append(source)
        if self.fail:
            raise RuntimeError("synthetic camera failure")
        result = build_synthetic_result(source=source)
        result["raw_image"] = frame.copy()
        result["annotated_image"] = frame.copy()
        result["image_shape"] = list(frame.shape)
        return result


class BatchWorkerTests(unittest.TestCase):
    def setUp(self):
        self._app = QCoreApplication.instance() or QCoreApplication([])

    def test_batch_is_sorted_unique_and_failure_isolated(self):
        from workers.inference_worker import BatchInferenceWorker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_root = root / "input"
            output_root = root / "output"
            (input_root / "a").mkdir(parents=True)
            (input_root / "b").mkdir(parents=True)
            image = np.zeros((12, 16, 3), dtype=np.uint8)
            for path in (input_root / "a" / "same.jpg", input_root / "b" / "same.jpg"):
                cv2.imencode(".jpg", image)[1].tofile(str(path))
            (input_root / "bad.jpg").write_bytes(b"not an image")

            summaries = []
            worker = BatchInferenceWorker(
                FakeBatchEngine(),
                input_root,
                {"threshold_version": "test_threshold"},
                {},
                output_root=output_root,
            )
            worker.finished_with_summary.connect(summaries.append)
            worker.run()

            summary = summaries[0]
            self.assertEqual((summary["total"], summary["completed"], summary["failed"]), (3, 2, 1))
            self.assertEqual(summary["status"], "completed_with_failures")
            relative_paths = [row["input_relative_path"] for row in summary["items"]]
            self.assertEqual(relative_paths, sorted(relative_paths, key=str.casefold))
            output_ids = [row["output_id"] for row in summary["items"]]
            self.assertEqual(len(output_ids), len(set(output_ids)))
            completed_json = [row["json"] for row in summary["items"] if row["status"] == "completed"]
            self.assertEqual(len(completed_json), 2)
            self.assertTrue(all(Path(path).is_file() for path in completed_json))
            self.assertTrue(Path(summary["batch_dir"]).is_absolute())
            manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "completed_with_failures")


class CameraWorkerTests(unittest.TestCase):
    def setUp(self):
        self._app = QCoreApplication.instance() or QCoreApplication([])

    def test_camera_emits_only_matching_inference_frames(self):
        from workers.camera_worker import CameraWorker

        frames = [(True, np.full((8, 8, 3), index, dtype=np.uint8)) for index in range(1, 5)]
        capture = FakeCapture(frames=frames)
        engine = FakeCameraEngine()
        emitted = []
        worker = CameraWorker(
            engine, {}, {}, infer_interval=2, capture_factory=capture.factory, max_frames=4
        )
        worker.frame_ready.connect(lambda image, result: emitted.append((image.copy(), result)))
        worker.run()
        self.assertEqual([item[1]["frame_id"] for item in emitted], [2, 4])
        self.assertEqual([item[1]["source_path"] for item in emitted], [
            "camera://0/frame/2", "camera://0/frame/4",
        ])
        self.assertEqual(len(engine.calls), 2)
        self.assertTrue(capture.released)

    def test_camera_failure_continues_and_never_emits_stale_result(self):
        from workers.camera_worker import CameraWorker

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        capture = FakeCapture(frames=[(True, frame.copy()), (True, frame.copy())])
        warnings = []
        emitted = []
        worker = CameraWorker(
            FakeCameraEngine(fail=True), {}, {}, infer_interval=1,
            capture_factory=capture.factory, max_frames=2,
        )
        worker.warning.connect(warnings.append)
        worker.frame_ready.connect(lambda image, result: emitted.append((image, result)))
        worker.run()
        self.assertEqual(len(warnings), 2)
        self.assertEqual(emitted, [])
        self.assertTrue(capture.released)

    def test_camera_open_failure_releases_capture(self):
        from workers.camera_worker import CameraWorker

        capture = FakeCapture(opened=False)
        errors = []
        worker = CameraWorker(FakeCameraEngine(), {}, {}, capture_factory=capture.factory, max_frames=1)
        worker.error.connect(errors.append)
        worker.run()
        self.assertEqual(errors, ["无法打开摄像头"])
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
