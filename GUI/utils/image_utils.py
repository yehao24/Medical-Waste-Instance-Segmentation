import cv2


def cv_rgb_to_qpixmap(image_rgb):
    from PyQt5.QtGui import QImage, QPixmap

    if image_rgb is None:
        raise ValueError("image_rgb is None")
    h, w, ch = image_rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def cv_bgr_to_qpixmap(image_bgr):
    if image_bgr is None:
        raise ValueError("image_bgr is None")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return cv_rgb_to_qpixmap(image_rgb)


def resize_keep_aspect(image, target_w, target_h):
    if image is None:
        return None
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return image
    scale = min(float(target_w) / w, float(target_h) / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def read_image_bgr(path):
    image = cv2.imdecode(__import__("numpy").fromfile(str(path), dtype=__import__("numpy").uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image

