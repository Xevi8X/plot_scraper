import cv2
import numpy as np
import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QApplication, QLabel, QMainWindow, QHBoxLayout, QVBoxLayout, QWidget,
    QDialog, QRadioButton, QPushButton, QDoubleSpinBox, QTextEdit
    )
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt
import csv

class LabelCV2(QLabel):
    def __init__(self, parent=None, on_lmb_click=None):
        super().__init__(parent)
        self.on_click = on_lmb_click  # store callback function

    def mousePressEvent(self, event):
        if self.on_click and event.button() == Qt.MouseButton.LeftButton:
            self.on_click(int(event.position().x()), int(event.position().y()))    
        super().mousePressEvent(event)

    def set_image(self, img):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        height, width, channel = img.shape
        bytes_per_line = 3 * width
        qimg = QImage(img.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()
        self.setPixmap(QPixmap.fromImage(qimg))

class DialogMarkerOptions(QDialog):
    def __init__(self):
        super().__init__()
        self.setFixedSize(300, 200)
        self.setWindowTitle("Marker options")

        self.result = None
        layout = QVBoxLayout()

        self.radio1 = QRadioButton("Plot")
        self.radio2 = QRadioButton("X-axis")
        self.radio3 = QRadioButton("Y-axis")

        layout.addWidget(self.radio1)

        self.textbox = QTextEdit()
        layout.addWidget(self.textbox)

        layout.addWidget(self.radio2)
        layout.addWidget(self.radio3)

        self.valuebox = QDoubleSpinBox()
        self.valuebox.setRange(-float('inf'), float('inf'))
        self.valuebox.setValue(0.0)
        layout.addWidget(self.valuebox)

        ok_button = QPushButton("OK")
        ok_button.clicked.connect(self.on_ok)
        layout.addWidget(ok_button)

        self.setLayout(layout)

    def on_ok(self):
        if self.radio1.isChecked():
            self.result = ("plot", self.textbox.toPlainText())
        elif self.radio2.isChecked():
            self.result = ("x-axis", self.valuebox.value())
        elif self.radio3.isChecked():
            self.result = ("y-axis", self.valuebox.value())
        
        self.accept()

class Image(QMainWindow):
    ARROW_MOVE_STEP = 1
    HUE_DIFF_THRESHOLD = 5
    MARKER_SIZE = 15
    MARKER_THICKNESS = 1
    MIN_CONTOUR_AREA = 3
    ZOOM_SIZE = 50
    ZOOM_SCALE = 5

    def __init__(self, path: Path):
        super().__init__()
        self.setWindowTitle("Plot scraper")
        self.plot_main = LabelCV2(on_lmb_click=self.on_lmb_click)
        self.plot_extracted = LabelCV2()
        self.plot_zoom = LabelCV2()
        self.parameters = QLabel()

        vlayout1 = QVBoxLayout()
        vlayout1.addWidget(QLabel("Original image"))
        vlayout1.addWidget(self.plot_main)
        vlayout1.addWidget(QLabel("Extracted plot"))
        vlayout1.addWidget(self.plot_extracted)

        vlayout2 = QVBoxLayout()
        vlayout2.addWidget(QLabel("Zoomed image"))
        vlayout2.addWidget(self.plot_zoom)
        vlayout2.addWidget(QLabel("Plot parameters:"))
        vlayout2.addWidget(self.parameters)
        vlayout2.addStretch()

        hlayout = QHBoxLayout()
        hlayout.addLayout(vlayout1)
        hlayout.addLayout(vlayout2)

        widget  = QWidget()
        widget.setLayout(hlayout)
        self.setCentralWidget(widget)

        self.path = path
        self.img = cv2.imread(self.path)
        self.img_extracted = self.img.copy()
        self.img_hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        self.axis_x = []
        self.axis_y = []

        if self.img is None:
            raise FileNotFoundError(f"Image at {self.path} not found")
        
        self.marker_position = None
        self.draw()

    def draw(self):
        self.canva = self.img.copy()

        if self.marker_position is not None:
            cv2.drawMarker(
                self.canva,
                self.marker_position,
                (0, 0, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=self.MARKER_SIZE,
                thickness=self.MARKER_THICKNESS
            )

            x, y = self.marker_position
            half_zoom = self.ZOOM_SIZE // 2
            h, w = self.canva.shape[:2]

            x1 = max(x - half_zoom, 0)
            y1 = max(y - half_zoom, 0)
            x2 = min(x + half_zoom, w)
            y2 = min(y + half_zoom, h)

            crop = self.canva[y1:y2, x1:x2]
            zoomed = cv2.resize(crop, (0, 0), fx=self.ZOOM_SCALE, fy=self.ZOOM_SCALE, interpolation=cv2.INTER_NEAREST)
            self.plot_zoom.set_image(zoomed)
        else:
            empty = np.zeros((self.ZOOM_SIZE * self.ZOOM_SCALE, self.ZOOM_SIZE * self.ZOOM_SCALE, 3), dtype=np.uint8)
            cv2.putText(empty, "No marker", (empty.shape[1] // 2 - self.ZOOM_SIZE * self.ZOOM_SCALE // 3, empty.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            self.plot_zoom.set_image(empty)

        self.plot_main.set_image(self.canva)
        self.plot_extracted.set_image(self.img_extracted)

        param_text = ""

        for p in self.axis_x:
            param_text += f"X-axis: pixel {p[0]} -> value {p[1]}\n"
        for p in self.axis_y:
            param_text += f"Y-axis: pixel {p[0]} -> value {p[1]}\n"

        self.parameters.setText(param_text)

    def process_marker(self):
        dialog = DialogMarkerOptions()
        if dialog.exec() == QDialog.DialogCode.Accepted:
            key, value = dialog.result

            if key == "plot":
                hue = self.img_hsv[self.marker_position[1], self.marker_position[0], 0]
                lower_bound = np.array([max(hue - self.HUE_DIFF_THRESHOLD, 0), 0, 0])
                upper_bound = np.array([min(hue + self.HUE_DIFF_THRESHOLD, 179), 255, 255])
                mask = cv2.inRange(self.img_hsv, lower_bound, upper_bound)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                raw = np.zeros_like(mask)

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area >= self.MIN_CONTOUR_AREA:
                        cv2.drawContours(raw, [cnt], -1, 255, thickness=cv2.FILLED)

                self.img_extracted = np.zeros_like(raw)

                def px2x(value):
                    if len(self.axis_x) < 2:
                        return value
                    (x1, v1), (x2, v2) = self.axis_x
                    return v1 + (value - x1) * (v2 - v1) / (x2 - x1)
                
                def py2y(value):
                    if len(self.axis_y) < 2:
                        return value
                    (y1, v1), (y2, v2) = self.axis_y
                    return v1 + (value - y1) * (v2 - v1) / (y2 - y1)

                data = []
                for x in range(self.img.shape[1]):
                    column = raw[:, x]
                    ys = np.where(column == 255)[0]
                    if len(ys) > 0:
                        y_mean = int(np.mean(ys))
                        cv2.circle(self.img_extracted, (x, y_mean), 0, 255, thickness=1)
                        data.append((px2x(x), py2y(y_mean)))

                csv_path = str(value) + '.csv'
                with open(csv_path, 'w', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(['x', 'y'])
                    writer.writerows(data)

            elif key == "x-axis":
                if len(self.axis_x) >= 2:
                    self.axis_x.pop(0)
                self.axis_x.append((self.marker_position[0], value))

            elif key == "y-axis":
                if len(self.axis_y) >= 2:
                    self.axis_y.pop(0)
                self.axis_y.append((self.marker_position[1], value))
                

        self.marker_position = None

    def on_lmb_click(self, x, y):
        self.marker_position = (x, y)
        self.draw()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
        
        if self.marker_position is not None:
            if key == Qt.Key.Key_Left:
                self.marker_position = (self.marker_position[0] - self.ARROW_MOVE_STEP, self.marker_position[1])
            elif key == Qt.Key.Key_Right:
                self.marker_position = (self.marker_position[0] + self.ARROW_MOVE_STEP, self.marker_position[1])
            elif key == Qt.Key.Key_Up:
                self.marker_position = (self.marker_position[0], self.marker_position[1] - self.ARROW_MOVE_STEP)
            elif key == Qt.Key.Key_Down:
                self.marker_position = (self.marker_position[0], self.marker_position[1] + self.ARROW_MOVE_STEP)
            elif key == Qt.Key.Key_Return or key == Qt.Key.Key_Enter:
                self.process_marker()
            self.draw()
            

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Image(Path("example1.png"))
    window.show()
    sys.exit(app.exec())
