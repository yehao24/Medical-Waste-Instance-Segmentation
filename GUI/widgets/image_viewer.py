from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QSizePolicy

from utils.image_utils import cv_bgr_to_qpixmap


class ImageViewer(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(720, 460)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setText("请选择图片或启动摄像头")
        self.setStyleSheet(
            "QLabel { background: #101820; color: #e8eef6; border: 1px solid #5d6d7e; font-size: 16px; }"
        )
        self._last_pixmap = None

    def set_image(self, image_bgr):
        pixmap = cv_bgr_to_qpixmap(image_bgr)
        self._last_pixmap = pixmap
        self._apply_scaled_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_scaled_pixmap()

    def _apply_scaled_pixmap(self):
        if self._last_pixmap is None:
            return
        self.setPixmap(self._last_pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

