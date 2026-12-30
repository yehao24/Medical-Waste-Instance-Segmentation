from abc import ABC, abstractmethod


class BaseSegEngine(ABC):
    @abstractmethod
    def predict_image(self, image_path, threshold_config=None, visual_options=None):
        raise NotImplementedError

    @abstractmethod
    def predict_frame(self, frame_bgr, source="camera", threshold_config=None, visual_options=None):
        raise NotImplementedError

