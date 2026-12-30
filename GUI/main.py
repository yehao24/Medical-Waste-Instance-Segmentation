import json
import os
import sys
from pathlib import Path

from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config import (
    APP_NAME,
    CLASS_META_PATH,
    DEFAULT_CAMERA_INFER_INTERVAL,
    LOG_FILE,
    MODEL_REGISTRY_PATH,
    OUTPUT_CAMERA_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    ROUTE_MAPPING_PATH,
    ULTRALYTICS_CONFIG_DIR,
)
from utils.config_utils import ensure_default_configs, resolve_active_model, threshold_config_for_mode
from utils.export_utils import export_camera_result, export_single_result
from utils.logging_utils import setup_logging
from utils.visualize import draw_segmentation_overlay
from widgets.image_viewer import ImageViewer
from widgets.result_table import ResultTable
from widgets.stats_panel import StatsPanel
from workers.camera_worker import CameraWorker
from workers.inference_worker import BatchInferenceWorker, ImageInferenceWorker, ModelLoadWorker


CONTEXT_CHOICES = {
    "COVID_BUFFER_CONTEXT_V1": [
        ("无法确认（保持 R7）", {}),
        ("接触患者样本/具有生物污染", {"patient_sample_contact": True}),
        ("含危险化学物质或残留", {"hazardous_chemical": True}),
        ("清洁、空置且无污染", {"clean_empty": True}),
    ],
    "INFUSION_BAG_CONTEXT_V1": [
        ("无法确认（保持 R7）", {}),
        ("放射性药物相关", {"radioactive_drug": True}),
        ("受控药品相关", {"controlled_drug": True}),
        ("其他专门规定", {"other_special_regulation": True}),
        ("细胞毒性药物残留", {"cytotoxic_drug": True}),
        ("感染区域使用或有生物污染", {"biological_contamination": True}),
        ("普通、无污染且已排空", {"ordinary_uncontaminated": True}),
    ],
    "PLASTIC_BOTTLE_CONTEXT_V1": [
        ("无法确认（保持 R7）", {}),
        ("含危险化学物质残留", {"hazardous_chemical_residue": True}),
        ("含药物残留", {"pharmaceutical_residue": True}),
        ("存在生物污染", {"biological_contamination": True}),
        ("清洁、空置且无污染", {"clean_empty": True}),
    ],
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1460, 920)

        ensure_default_configs(PROJECT_ROOT)
        self.logger = setup_logging(LOG_FILE)
        self.model_entry, self.bound_threshold_config = resolve_active_model(
            PROJECT_ROOT,
            MODEL_REGISTRY_PATH,
            ROUTE_MAPPING_PATH,
        )

        self.engine = None
        self.current_image_path = None
        self.current_folder = None
        self.current_result = None
        self.model_worker = None
        self.image_worker = None
        self.batch_worker = None
        self.camera_worker = None

        self._build_ui()
        self._configure_threshold_ui()
        self._set_busy(False)
        self.statusBar().showMessage("启动配置校验通过，正在加载唯一活动模型")
        QTimer.singleShot(200, self.load_active_model)

    def _build_ui(self):
        self.viewer = ImageViewer()
        self.path_label = QLabel("未选择图片")
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.viewer, stretch=1)
        left_layout.addWidget(self.path_label)

        self.model_label = QLabel("YOLOv26-seg HCO + RTCP-Lite")
        self.model_status_label = QLabel("状态：就绪")
        self.model_info_button = QPushButton("查看运行信息")
        self.model_info_button.clicked.connect(self.show_run_info)

        self.select_image_button = QPushButton("选择图片")
        self.select_image_button.clicked.connect(self.select_image)
        self.detect_button = QPushButton("开始检测")
        self.detect_button.clicked.connect(self.start_image_detection)

        self.select_folder_button = QPushButton("选择文件夹")
        self.select_folder_button.clicked.connect(self.select_folder)
        self.batch_button = QPushButton("开始批量检测")
        self.batch_button.clicked.connect(self.start_batch_detection)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)

        self.start_camera_button = QPushButton("启动摄像头")
        self.start_camera_button.clicked.connect(self.start_camera)
        self.stop_camera_button = QPushButton("停止摄像头")
        self.stop_camera_button.clicked.connect(self.stop_camera)
        self.stop_camera_button.setEnabled(False)
        self.camera_interval_combo = QComboBox()
        for value in [1, 2, 3, 5]:
            self.camera_interval_combo.addItem(str(value), value)
        self.camera_interval_combo.setCurrentText(str(DEFAULT_CAMERA_INFER_INTERVAL))

        self.threshold_mode_combo = QComboBox()
        self.threshold_mode_combo.addItem("标准", "standard")
        self.threshold_mode_combo.addItem("高召回", "high_recall")
        self.threshold_mode_combo.addItem("类别自定义", "custom")
        self.threshold_mode_combo.currentIndexChanged.connect(self._update_threshold_description)
        self.threshold_description = QLabel()
        self.threshold_description.setWordWrap(True)
        self.threshold_description.setMinimumHeight(self.threshold_description.fontMetrics().lineSpacing() * 2)

        self.show_mask_cb = QCheckBox("显示 mask")
        self.show_mask_cb.setChecked(True)
        self.show_contour_cb = QCheckBox("显示轮廓")
        self.show_contour_cb.setChecked(True)
        self.show_bbox_cb = QCheckBox("显示 bbox")
        self.show_bbox_cb.setChecked(True)
        self.show_label_cb = QCheckBox("显示类别与路径")
        self.show_label_cb.setChecked(True)
        self.show_conf_cb = QCheckBox("显示置信度")
        self.show_conf_cb.setChecked(True)

        self.stats = StatsPanel()
        self.context_button = QPushButton("补充所选 R7 上下文")
        self.context_button.clicked.connect(self.resolve_selected_context)
        self.context_button.setEnabled(False)
        self.override_button = QPushButton("人工修正所选路径")
        self.override_button.clicked.connect(self.override_selected_route)
        self.override_button.setEnabled(False)
        self.save_button = QPushButton("保存当前结果")
        self.save_button.clicked.connect(self.save_current_result)
        self.save_button.setEnabled(False)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.addWidget(self._model_group())
        controls_layout.addWidget(self._image_group())
        controls_layout.addWidget(self._batch_group())
        controls_layout.addWidget(self._camera_group())
        controls_layout.addWidget(self._threshold_group())
        controls_layout.addWidget(self._visual_group())
        controls_layout.addWidget(self._stats_group())
        controls_layout.addWidget(self.context_button)
        controls_layout.addWidget(self.override_button)
        controls_layout.addWidget(self.save_button)
        disclaimer = QLabel("")
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #8a3b12;")
        disclaimer.setMinimumHeight(disclaimer.fontMetrics().lineSpacing())
        controls_layout.addWidget(disclaimer)
        controls_layout.addStretch()

        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(controls)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)

        self.table = ResultTable()
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(115)
        self.details.setPlaceholderText("选择一个实例可查看 bbox、阈值、规则和上下文详情")

        center = QWidget()
        layout = QVBoxLayout(center)
        layout.addWidget(splitter, stretch=4)
        layout.addWidget(QLabel("实例与管理路径结果"))
        layout.addWidget(self.table, stretch=2)
        layout.addWidget(self.details)
        self.setCentralWidget(center)

    def _model_group(self):
        group = QGroupBox("唯一活动模型")
        layout = QVBoxLayout(group)
        layout.addWidget(self.model_label)
        layout.addWidget(self.model_status_label)
        layout.addWidget(self.model_info_button)
        return group

    def _image_group(self):
        group = QGroupBox("单张图片")
        layout = QHBoxLayout(group)
        layout.addWidget(self.select_image_button)
        layout.addWidget(self.detect_button)
        return group

    def _batch_group(self):
        group = QGroupBox("文件夹批量")
        layout = QVBoxLayout(group)
        row = QHBoxLayout()
        row.addWidget(self.select_folder_button)
        row.addWidget(self.batch_button)
        layout.addLayout(row)
        layout.addWidget(self.progress_bar)
        return group

    def _camera_group(self):
        group = QGroupBox("摄像头")
        layout = QFormLayout(group)
        layout.addRow("每 N 帧推理", self.camera_interval_combo)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self.start_camera_button)
        row_layout.addWidget(self.stop_camera_button)
        layout.addRow(row)
        return group

    def _threshold_group(self):
        group = QGroupBox("模型绑定阈值")
        layout = QFormLayout(group)
        layout.addRow("模式", self.threshold_mode_combo)
        layout.addRow(self.threshold_description)
        return group

    def _visual_group(self):
        group = QGroupBox("显示选项")
        layout = QVBoxLayout(group)
        for widget in (self.show_mask_cb, self.show_contour_cb, self.show_bbox_cb, self.show_label_cb, self.show_conf_cb):
            layout.addWidget(widget)
        return group

    def _stats_group(self):
        group = QGroupBox("统计信息")
        layout = QVBoxLayout(group)
        layout.addWidget(self.stats)
        return group

    def _configure_threshold_ui(self):
        default_mode = self.bound_threshold_config["default_mode"]
        index = self.threshold_mode_combo.findData(default_mode)
        self.threshold_mode_combo.setCurrentIndex(max(0, index))
        locked = self.bound_threshold_config["threshold_ui_policy"] == "locked"
        self.threshold_mode_combo.setEnabled(not locked)
        self._update_threshold_description()

    def _update_threshold_description(self):
        self.threshold_description.clear()

    def _threshold_config(self):
        mode = self.threshold_mode_combo.currentData() or self.bound_threshold_config["default_mode"]
        return threshold_config_for_mode(self.bound_threshold_config, mode)

    def _visual_options(self):
        return {
            "show_mask": self.show_mask_cb.isChecked(),
            "show_contour": self.show_contour_cb.isChecked(),
            "show_bbox": self.show_bbox_cb.isChecked(),
            "show_label": self.show_label_cb.isChecked(),
            "show_conf": self.show_conf_cb.isChecked(),
        }

    def load_active_model(self):
        self._set_busy(True)
        self.statusBar().showMessage(f"正在加载模型：{self.model_entry['path']}")
        self.model_worker = ModelLoadWorker(
            model_entry=self.model_entry,
            threshold_config=self.bound_threshold_config,
            class_meta_path=CLASS_META_PATH,
            mapping_path=ROUTE_MAPPING_PATH,
            logger=self.logger,
        )
        self.model_worker.loaded.connect(self._on_model_loaded)
        self.model_worker.error.connect(self._on_worker_error)
        self.model_worker.finished.connect(lambda: self._set_busy(False))
        self.model_worker.start()

    def _on_model_loaded(self, engine, message):
        self.engine = engine
        self.statusBar().showMessage(message)

    def show_run_info(self):
        threshold = self.bound_threshold_config
        text = (
            f"模型：{self.model_entry['display_name']}\n"
            f"model_id：{self.model_entry['model_id']}\n"
            f"实验：{self.model_entry['experiment_id']}，seed={self.model_entry['seed']}\n"
            f"数据版本：{self.model_entry['dataset_version']}\n"
            f"checkpoint SHA-256：{self.model_entry['checkpoint_sha256']}\n\n"
            f"阈值版本：{threshold['threshold_version']}（{threshold['status']}）\n"
            f"阈值界面策略：{threshold['threshold_ui_policy']}\n"
            f"阈值文件 SHA-256：{self.model_entry['threshold_profile_sha256']}\n\n"
            f"映射版本：{self.model_entry['mapping_id']}\n"
            f"映射 SHA-256：{self.model_entry['mapping_sha256']}"
        )
        QMessageBox.information(self, "运行信息", text)

    def select_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(PROJECT_ROOT), "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        self.current_image_path = Path(path)
        self.path_label.setText(str(self.current_image_path))
        self._clear_current_result()
        try:
            import cv2
            import numpy as np

            image = cv2.imdecode(np.fromfile(str(self.current_image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法解码图片")
            self.viewer.set_image(image)
        except Exception as exc:
            self.statusBar().showMessage(f"图片预览失败：{exc}")

    def start_image_detection(self):
        if not self._require_engine() or not self.current_image_path:
            if not self.current_image_path:
                QMessageBox.warning(self, "图片错误", "请先选择图片。")
            return
        self._set_busy(True)
        self.statusBar().showMessage("正在进行单张图片实例分割与路径映射")
        self.image_worker = ImageInferenceWorker(
            self.engine, self.current_image_path, self._threshold_config(), self._visual_options()
        )
        self.image_worker.result_ready.connect(self._on_result_ready)
        self.image_worker.error.connect(self._on_worker_error)
        self.image_worker.finished.connect(lambda: self._set_busy(False))
        self.image_worker.start()

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹", str(PROJECT_ROOT))
        if folder:
            self.current_folder = Path(folder)
            self.statusBar().showMessage(f"已选择文件夹：{self.current_folder}")

    def start_batch_detection(self):
        if not self._require_engine():
            return
        if not self.current_folder:
            QMessageBox.warning(self, "文件夹错误", "请先选择文件夹。")
            return
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.statusBar().showMessage("正在批量处理；单图失败不会中断整批")
        self.batch_worker = BatchInferenceWorker(
            self.engine, self.current_folder, self._threshold_config(), self._visual_options()
        )
        self.batch_worker.progress.connect(self._on_batch_progress)
        self.batch_worker.item_ready.connect(self._on_result_ready)
        self.batch_worker.error.connect(self._on_batch_warning)
        self.batch_worker.finished_with_summary.connect(self._on_batch_finished)
        self.batch_worker.finished.connect(lambda: self._set_busy(False))
        self.batch_worker.start()

    def start_camera(self):
        if not self._require_engine() or (self.camera_worker and self.camera_worker.isRunning()):
            return
        self._clear_current_result()
        self._set_camera_running(True)
        self.statusBar().showMessage("正在启动摄像头；仅推理帧可作为结果保存")
        self.camera_worker = CameraWorker(
            self.engine,
            self._threshold_config(),
            self._visual_options(),
            camera_index=0,
            infer_interval=self.camera_interval_combo.currentData(),
            logger=self.logger,
        )
        self.camera_worker.frame_ready.connect(self._on_camera_frame)
        self.camera_worker.fps_ready.connect(self.stats.update_fps)
        self.camera_worker.warning.connect(self._on_camera_warning)
        self.camera_worker.error.connect(self._on_camera_error)
        self.camera_worker.stopped.connect(lambda: self._set_camera_running(False))
        self.camera_worker.start()

    def stop_camera(self):
        if self.camera_worker and self.camera_worker.isRunning():
            self.statusBar().showMessage("正在停止摄像头")
            self.camera_worker.stop()
            self.camera_worker.wait(3000)

    def _on_result_ready(self, result):
        self.current_result = result
        image = result.get("annotated_image")
        if image is not None:
            self.viewer.set_image(image)
        self.table.update_result(result)
        self.stats.update_result(result)
        self.save_button.setEnabled(True)
        self._on_table_selection_changed()
        self.statusBar().showMessage(
            f"检测完成：{result['summary']['total_instances']} 个实例，"
            f"R7 待确认 {result['summary']['context_required_count']} 个，"
            f"耗时 {result['inference_time_ms']:.1f} ms"
        )

    def _on_camera_frame(self, frame, result):
        self.viewer.set_image(frame)
        if result is None:
            self._clear_current_result(clear_viewer=False)
            return
        self.current_result = result
        self.path_label.setText(f"摄像头 0 / 推理帧 {result['frame_id']}")
        self.table.update_result(result)
        self.stats.update_result(result)
        self.save_button.setEnabled(True)
        self._on_table_selection_changed()

    def _on_batch_progress(self, percent, name):
        self.progress_bar.setValue(percent)
        self.statusBar().showMessage(f"批量处理中：{name} ({percent}%)")

    def _on_batch_finished(self, summary):
        if summary["status"] != "stopped":
            self.progress_bar.setValue(100)
        message = (
            f"状态：{summary['status']}\n总数：{summary['total']}\n"
            f"完成：{summary['completed']}\n失败：{summary['failed']}\n停止：{summary['stopped']}\n\n"
            f"输出目录：\n{summary['batch_dir']}"
        )
        self.statusBar().showMessage(
            f"批量结束：完成 {summary['completed']}，失败 {summary['failed']}，停止 {summary['stopped']}"
        )
        QMessageBox.information(self, "批量处理结果", message)

    def _on_table_selection_changed(self):
        detection = self.table.selected_detection()
        self.context_button.setEnabled(bool(detection and detection.get("context_required")))
        self.override_button.setEnabled(detection is not None)
        if detection is None:
            self.details.clear()
            return
        details = {
            "instance_id": detection.get("instance_id"),
            "bbox_xyxy": detection.get("bbox_xyxy"),
            "mask_area_ratio": detection.get("mask_area_ratio"),
            "threshold_used": detection.get("threshold_used"),
            "auto_threshold_used": detection.get("auto_threshold_used"),
            "context_rule_id": detection.get("context_rule_id"),
            "context_answers": detection.get("context_answers"),
            "override_rule": detection.get("override_rule"),
            "override_reason": detection.get("override_reason"),
            "r5_reason": detection.get("r5_reason"),
        }
        self.details.setPlainText(json.dumps(details, ensure_ascii=False, indent=2))

    def resolve_selected_context(self):
        detection = self.table.selected_detection()
        if not detection or not detection.get("context_required"):
            return
        choices = CONTEXT_CHOICES.get(detection.get("context_rule_id"))
        if not choices:
            QMessageBox.warning(self, "上下文规则错误", "该实例没有可用的上下文问题。")
            return
        labels = [label for label, _ in choices]
        label, ok = QInputDialog.getItem(
            self, "补充上下文", f"{detection.get('zh_name')}：请选择最符合实际情况的描述", labels, 0, False
        )
        if not ok:
            return
        answers = dict(choices[labels.index(label)][1])
        self.engine.route_engine.resolve_context(detection, answers)
        self._refresh_mutated_result()

    def override_selected_route(self):
        detection = self.table.selected_detection()
        if not detection:
            return
        routes = self.engine.route_engine.routes
        labels = [f"{route} {routes[route]['zh_name']}" for route in sorted(routes)]
        selected, ok = QInputDialog.getItem(self, "人工修正路径", "选择修正后的路径", labels, 0, False)
        if not ok:
            return
        reason, ok = QInputDialog.getText(self, "人工修正原因", "请输入简短、可审计的修正原因")
        if not ok:
            return
        try:
            self.engine.route_engine.operator_override(detection, selected.split()[0], reason)
        except Exception as exc:
            QMessageBox.warning(self, "无法修正", str(exc))
            return
        self._refresh_mutated_result()

    def _refresh_mutated_result(self):
        if not self.current_result:
            return
        detections = self.current_result.get("detections", [])
        self.current_result["summary"] = self.engine.route_engine.summarize(detections)
        raw_image = self.current_result.get("raw_image")
        if raw_image is not None:
            self.current_result["annotated_image"] = draw_segmentation_overlay(
                raw_image, detections, **self._visual_options()
            )
            self.viewer.set_image(self.current_result["annotated_image"])
        selected_index = self.table.selected_detection_index()
        self.table.update_result(self.current_result)
        self.stats.update_result(self.current_result)
        if selected_index is not None and selected_index < self.table.rowCount():
            self.table.selectRow(selected_index)
        self._on_table_selection_changed()

    def save_current_result(self):
        if not self.current_result:
            QMessageBox.warning(self, "保存错误", "当前帧没有可保存的推理结果。")
            return
        try:
            source = str(self.current_result.get("source_path", "result"))
            if source.startswith("camera://"):
                paths = export_camera_result(self.current_result, OUTPUT_CAMERA_DIR)
            else:
                paths = export_single_result(self.current_result, OUTPUT_DIR, stem=Path(source).stem)
            self.logger.info("Exported current result: %s", paths)
            QMessageBox.information(
                self,
                "保存并校验成功",
                f"Overlay：{paths['overlay']}\n"
                f"实例 ID mask：{paths['instance_mask']}\n"
                f"CSV：{paths['csv']}\nJSON：{paths['json']}",
            )
        except Exception as exc:
            self.logger.exception("Save failed")
            QMessageBox.critical(self, "保存或导出校验失败", str(exc))

    def _clear_current_result(self, clear_viewer=False):
        self.current_result = None
        self.table.update_result(None)
        self.stats.update_result(None)
        self.details.clear()
        self.context_button.setEnabled(False)
        self.override_button.setEnabled(False)
        self.save_button.setEnabled(False)
        if clear_viewer:
            self.viewer.clear()

    def _on_batch_warning(self, message):
        self.logger.warning(message)
        self.statusBar().showMessage(f"批量警告：{message}")

    def _on_camera_warning(self, message):
        self.logger.warning(message)
        self.statusBar().showMessage(message)

    def _on_camera_error(self, message):
        self.logger.error(message)
        QMessageBox.critical(self, "摄像头错误", message)

    def _on_worker_error(self, message):
        self.logger.error(message)
        QMessageBox.critical(self, "错误", message)
        self.statusBar().showMessage(message)

    def _require_engine(self):
        if self.engine is None:
            QMessageBox.warning(self, "模型未加载", "唯一活动模型尚未成功加载。")
            return False
        return True

    def _set_busy(self, busy):
        enabled = not busy and not self._camera_is_running()
        for widget in (self.select_image_button, self.detect_button, self.select_folder_button, self.batch_button):
            widget.setEnabled(enabled)

    def _set_camera_running(self, running):
        self.start_camera_button.setEnabled(not running)
        self.stop_camera_button.setEnabled(running)
        for widget in (self.select_image_button, self.detect_button, self.select_folder_button, self.batch_button):
            widget.setEnabled(not running)
        if not running:
            self.statusBar().showMessage("摄像头已停止")

    def _camera_is_running(self):
        return bool(self.camera_worker and self.camera_worker.isRunning())

    def closeEvent(self, event):
        try:
            self.stop_camera()
            if self.batch_worker and self.batch_worker.isRunning():
                self.batch_worker.stop()
                self.batch_worker.wait(3000)
        finally:
            event.accept()


def main():
    os.chdir(PROJECT_ROOT)
    ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))
    app = QApplication(sys.argv)
    icon_path = PROJECT_ROOT / "assets" / "icon.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    try:
        window = MainWindow()
    except Exception as exc:
        QMessageBox.critical(None, "启动校验失败", f"GUI 已阻止启动：\n{exc}")
        return 1
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
