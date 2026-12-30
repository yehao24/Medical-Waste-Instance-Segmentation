from PyQt5.QtWidgets import QFormLayout, QGridLayout, QLabel, QVBoxLayout, QWidget


class StatsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.time_label = QLabel("-")
        self.total_label = QLabel("0")
        self.priority_label = QLabel("0")
        self.review_label = QLabel("0")
        self.context_label = QLabel("0")
        self.override_label = QLabel("0")
        self.fps_label = QLabel("-")
        self.route_labels = {f"R{index}": QLabel("0") for index in range(8)}

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("推理耗时", self.time_label)
        form.addRow("目标数量", self.total_label)
        form.addRow("高优先级提示", self.priority_label)
        form.addRow("低置信度复核", self.review_label)
        form.addRow("R7 待确认", self.context_label)
        form.addRow("人工覆盖", self.override_label)
        form.addRow("摄像头 FPS", self.fps_label)
        layout.addLayout(form)

        route_grid = QGridLayout()
        for index, (route, label) in enumerate(self.route_labels.items()):
            route_grid.addWidget(QLabel(route), index // 4, (index % 4) * 2)
            route_grid.addWidget(label, index // 4, (index % 4) * 2 + 1)
        layout.addLayout(route_grid)

    def clear_result(self):
        self.time_label.setText("-")
        self.total_label.setText("0")
        self.priority_label.setText("0")
        self.review_label.setText("0")
        self.context_label.setText("0")
        self.override_label.setText("0")
        for label in self.route_labels.values():
            label.setText("0")

    def update_result(self, result):
        if not result:
            self.clear_result()
            return
        summary = result.get("summary", {})
        self.time_label.setText(f"{float(result.get('inference_time_ms', 0.0)):.1f} ms")
        self.total_label.setText(str(summary.get("total_instances", 0)))
        self.priority_label.setText(str(summary.get("high_priority_count", 0)))
        self.review_label.setText(str(summary.get("low_confidence_review_count", 0)))
        self.context_label.setText(str(summary.get("context_required_count", 0)))
        self.override_label.setText(str(summary.get("operator_override_count", 0)))
        route_counts = summary.get("route_counts_resolved", {})
        for route, label in self.route_labels.items():
            label.setText(str(route_counts.get(route, 0)))

    def update_fps(self, fps):
        self.fps_label.setText(f"{float(fps):.1f}")
