from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QVBoxLayout, QWidget, QPlainTextEdit,
    QApplication
)

from gui.drop_area import DropArea
from gui.processing import run_operation
from gui.styles import STYLE


PREVIEW_MAX_WIDTH = 1600


class PreviewDialog(QDialog):
    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Terra — {Path(image_path).name}")
        self.resize(1100, 750)

        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        image_label = QLabel()
        image_label.setAlignment(Qt.AlignCenter)

        reader = QImageReader(str(image_path))
        original_size = reader.size()
        if original_size.isValid() and original_size.width() > PREVIEW_MAX_WIDTH:
            scaled_height = round(original_size.height() * PREVIEW_MAX_WIDTH / original_size.width())
            reader.setScaledSize(QSize(PREVIEW_MAX_WIDTH, scaled_height))

        image = reader.read()
        if image.isNull():
            image_label.setText(f"Could not display preview:\n{reader.errorString()}")
        else:
            image_label.setPixmap(QPixmap.fromImage(image))

        scroll.setWidget(image_label)
        layout.addWidget(scroll)
        self.setStyleSheet(STYLE)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Terra")
        self.setMinimumSize(540, 650)
        self.resize(620, 720)
        self.files = []

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(26, 24, 26, 20)
        layout.setSpacing(16)

        header = QVBoxLayout()
        header.setSpacing(3)

        logo = QLabel("TERRA")
        logo.setObjectName("Logo")
        subtitle = QLabel("LANDSCAPE IMAGE PROCESSING")
        subtitle.setObjectName("Subtitle")
        header.addWidget(logo)
        header.addWidget(subtitle)
        layout.addLayout(header)

        self.drop_area = DropArea()
        self.drop_area.files_changed.connect(self._files_changed)
        layout.addWidget(self.drop_area)

        self.log = QPlainTextEdit()
        self.log.setObjectName("ActivityLog")
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Processing steps will appear here.")
        self.log.setMaximumHeight(125)
        self.log.setMinimumHeight(90)
        layout.addWidget(self.log)

        grid = QGridLayout()
        grid.setSpacing(10)

        self.buttons = {}
        definitions = [
            ("panorama", "PANORAMA\nImage stitching", 0, 0),
            ("hdr", "HDR\nExposure merging", 0, 1),
            ("hdr_panorama", "HDR PANORAMA\nHDR + stitching", 1, 0),
            ("blend", "ND BLENDING\nAverage exposure", 1, 1),
        ]

        for key, text, row, column in definitions:
            button = QPushButton(text)
            button.setMinimumHeight(78)
            button.clicked.connect(lambda checked=False, operation=key: self._process(operation))
            grid.addWidget(button, row, column)
            self.buttons[key] = button

        layout.addLayout(grid)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Status")
        layout.addWidget(self.status_label)

        self.setStyleSheet(STYLE)

    def _files_changed(self, files):
        self.files = files

    def _append_step(self, message):
        self.log.appendPlainText(message)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        QApplication.processEvents()

    def _process(self, operation):
        if not self.files:
            QMessageBox.information(self, "Terra", "Drop photographs into the input area first.")
            return

        self.log.clear()
        self._set_busy(True)
        self.status_label.setText("Processing…")
        self._append_step("Starting…")

        try:
            output = run_operation(operation, self.files, self._append_step)
            self.status_label.setText(f"Saved: {output}")
            PreviewDialog(output, self).exec()
        except Exception as error:
            self.status_label.setText("Processing failed")
            self._append_step(f"Error: {error}")
            QMessageBox.critical(self, "Terra — Processing failed", str(error))
        finally:
            self._set_busy(False)

    def _set_busy(self, busy):
        for button in self.buttons.values():
            button.setDisabled(busy)
        self.drop_area.setDisabled(busy)
