import time

import cv2
from PyQt5.QtCore import QThread, pyqtSignal


class CameraWorker(QThread):
    frame_ready = pyqtSignal(object, object)
    fps_ready = pyqtSignal(float)
    warning = pyqtSignal(str)
    error = pyqtSignal(str)
    stopped = pyqtSignal()

    def __init__(
        self,
        engine,
        threshold_config,
        visual_options,
        camera_index=0,
        infer_interval=3,
        logger=None,
        parent=None,
        capture_factory=None,
        max_frames=None,
    ):
        super().__init__(parent)
        self.engine = engine
        self.threshold_config = dict(threshold_config)
        self.visual_options = dict(visual_options)
        self.camera_index = int(camera_index)
        self.infer_interval = max(1, int(infer_interval))
        self.logger = logger
        self.capture_factory = capture_factory or cv2.VideoCapture
        self.max_frames = None if max_frames is None else max(1, int(max_frames))
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        capture = self.capture_factory(self.camera_index)
        frame_index = 0
        last_time = time.perf_counter()
        try:
            if not capture.isOpened():
                self.error.emit("无法打开摄像头")
                return

            while self._running:
                ok, frame = capture.read()
                if not ok or frame is None:
                    message = "摄像头取帧失败"
                    if self.logger:
                        self.logger.warning(message)
                    self.warning.emit(message)
                    self.msleep(30)
                    continue

                frame_index += 1
                result = None
                display_frame = frame
                if frame_index % self.infer_interval == 0:
                    try:
                        result = self.engine.predict_frame(
                            frame,
                            source=f"camera://{self.camera_index}/frame/{frame_index}",
                            threshold_config=self.threshold_config,
                            visual_options=self.visual_options,
                        )
                        result["camera_index"] = self.camera_index
                        result["frame_id"] = frame_index
                        result["is_stale"] = False
                        display_frame = result.get("annotated_image", frame)
                    except Exception as exc:
                        message = f"第 {frame_index} 帧推理失败，已跳过：{exc}"
                        if self.logger:
                            self.logger.exception(message)
                        self.warning.emit(message)

                # Only publish frames that were actually inferred. The displayed image,
                # table data and saveable result therefore always share one frame_id.
                if result is not None:
                    self.frame_ready.emit(display_frame, result)
                now = time.perf_counter()
                elapsed = now - last_time
                if elapsed > 0:
                    self.fps_ready.emit(1.0 / elapsed)
                last_time = now
                if self.max_frames is not None and frame_index >= self.max_frames:
                    break
                self.msleep(1)
        finally:
            capture.release()
            self.stopped.emit()
