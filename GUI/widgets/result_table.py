from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem


HEADERS = [
    "序号", "中文类别", "原始类别", "置信度", "决定状态",
    "默认路径", "当前路径", "风险提示", "mask面积",
]

ROUTE_COLORS = {
    "R0": QColor(220, 245, 224),
    "R1": QColor(255, 231, 199),
    "R2": QColor(255, 205, 205),
    "R3": QColor(236, 218, 255),
    "R4": QColor(255, 205, 205),
    "R5": QColor(255, 190, 175),
    "R6": QColor(214, 231, 255),
    "R7": QColor(255, 246, 180),
}


class ResultTable(QTableWidget):
    def __init__(self, parent=None):
        super().__init__(0, len(HEADERS), parent)
        self.setHorizontalHeaderLabels(HEADERS)
        self.setAlternatingRowColors(False)
        self.setSortingEnabled(False)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.verticalHeader().setVisible(False)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        widths = [55, 145, 170, 75, 150, 95, 160, 160, 90]
        for index, width in enumerate(widths):
            self.setColumnWidth(index, width)
        self._detections = []

    def update_result(self, result):
        self._detections = list(result.get("detections", [])) if result else []
        self.setRowCount(len(self._detections))
        for row, detection in enumerate(self._detections):
            route = detection.get("resolved_route", "")
            warnings = list(detection.get("secondary_warnings") or [])
            if detection.get("is_high_priority"):
                warnings.insert(0, "高优先级")
            values = [
                detection.get("instance_id", row + 1),
                detection.get("zh_name", ""),
                detection.get("raw_class_name", detection.get("class_name", "")),
                f"{float(detection.get('confidence', detection.get('conf', 0.0))):.4f}",
                detection.get("decision_state", ""),
                detection.get("default_route", ""),
                f"{route} {detection.get('route_zh_name', '')}",
                "；".join(warnings) or "-",
                int(round(float(detection.get("mask_area", 0)))),
            ]
            background = ROUTE_COLORS.get(route)
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if background is not None:
                    item.setBackground(background)
                self.setItem(row, column, item)

    def selected_detection(self):
        row = self.currentRow()
        if 0 <= row < len(self._detections):
            return self._detections[row]
        return None

    def selected_detection_index(self):
        row = self.currentRow()
        return row if 0 <= row < len(self._detections) else None
