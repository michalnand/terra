
from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QGuiApplication, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QVBoxLayout, QHBoxLayout, QWidget, QPlainTextEdit,
    QApplication
)

from gui.drop_area import DropArea
from gui.processing import run_operation
from gui.styles import STYLE
import cv2

PREVIEW_MAX_WIDTH = 1200


class PreviewDialog(QDialog):
    def __init__(self, image_path, parent=None):
        super().__init__(parent)

        self.setWindowTitle(f"Terra — {Path(image_path).name}")
        self.setStyleSheet(STYLE)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        image_label = QLabel()
        image_label.setAlignment(Qt.AlignCenter)

        try:
            # Read image dimensions without decoding the full image.
            height, width = cv2.imcount(str(image_path)), 0

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_REDUCED_COLOR_8
            )

            if image is None:
                raise RuntimeError("OpenCV could not read the image.")

            # Resize to maximum 1200 px width.
            height, width = image.shape[:2]

            if width > PREVIEW_MAX_WIDTH:
                scale = PREVIEW_MAX_WIDTH / width

                image = cv2.resize(
                    image,
                    (
                        PREVIEW_MAX_WIDTH,
                        round(height * scale)
                    ),
                    interpolation=cv2.INTER_AREA
                )

            # Convert BGR to RGB.
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            height, width = image.shape[:2]

            from PySide6.QtGui import QImage

            qimage = QImage(
                image.data,
                width,
                height,
                image.strides[0],
                QImage.Format_RGB888
            ).copy()

            pixmap = QPixmap.fromImage(qimage)

            screen = QGuiApplication.primaryScreen()
            available = screen.availableGeometry()

            pixmap = pixmap.scaled(
                min(PREVIEW_MAX_WIDTH, available.width() - 60),
                available.height() - 100,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )

            image_label.setPixmap(pixmap)

            self.resize(
                pixmap.width() + 24,
                pixmap.height() + 24
            )

        except Exception as error:
            image_label.setText(
                f"Could not display preview:\n{error}"
            )
            self.resize(600, 300)

        layout.addWidget(image_label)




class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Terra")
        self.setMinimumSize(540, 650)
        self.resize(620, 760)

        self.files = []

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(26, 24, 26, 20)
        layout.setSpacing(16)

        # Header: logo and subtitle on one line.
        header = QHBoxLayout()
        header.setSpacing(14)

        logo = QLabel("TERRA")
        logo.setObjectName("Logo")

        subtitle = QLabel("LANDSCAPE IMAGE PROCESSING")
        subtitle.setObjectName("Subtitle")

        header.addWidget(logo)
        header.addWidget(subtitle)
        header.addStretch()

        layout.addLayout(header)

        # Input area.
        self.drop_area = DropArea()
        self.drop_area.files_changed.connect(self._files_changed)
        layout.addWidget(self.drop_area)

        # Activity console.
        self.log = QPlainTextEdit()
        self.log.setObjectName("ActivityLog")
        self.log.setReadOnly(True)
        self.log.setPlaceholderText(
            "Processing steps will appear here."
        )
        self.log.setMaximumHeight(125)
        self.log.setMinimumHeight(90)

        layout.addWidget(self.log)

        # Processing buttons.
        grid = QGridLayout()
        grid.setSpacing(10)

        self.buttons = {}

        definitions = [
            ("panorama", "PANORAMA\nImage stitching", 0, 0),
            ("hdr", "HDR\nExposure merging", 0, 1),

            ("hdr_panorama", "HDR PANORAMA\nHDR + stitching", 1, 0),
            ("blend", "ND BLENDING\nAverage exposure", 1, 1),

            ("nightsky", "NIGHT SKY BLENDING\nStar alignment + stacking", 2, 0),
            ("startrails", "STAR TRAILS\nStar trail stacking", 2, 1),
        ]

        for key, text, row, column in definitions:
            button = QPushButton(text)
            button.setMinimumHeight(78)

            button.clicked.connect(
                lambda checked=False, operation=key:
                self._process(operation)
            )

            grid.addWidget(button, row, column)
            self.buttons[key] = button

        layout.addLayout(grid)

        # Status.
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("Status")
        layout.addWidget(self.status_label)

        self.setStyleSheet(STYLE)

    def _files_changed(self, files):
        self.files = files

        # Start a fresh console for each newly loaded selection.
        self.log.clear()

        self.status_label.setText(
            f"{len(files)} images loaded" if files else "Ready"
        )

    def _append_step(self, message):
        self.log.appendPlainText(message)

        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum()
        )

        QApplication.processEvents()

    def _process(self, operation):
        if not self.files:
            QMessageBox.information(
                self,
                "Terra",
                "Drop photographs into the input area first."
            )
            return

        self.log.clear()
        self._set_busy(True)

        self.status_label.setText("Processing…")
        self._append_step("Starting…")

        try:
            output = run_operation(
                operation,
                self.files,
                self._append_step
            )

            self.status_label.setText(f"Saved: {output}")

            PreviewDialog(output, self).exec()

        except Exception as error:
            self.status_label.setText("Processing failed")
            self._append_step(f"Error: {error}")

            QMessageBox.critical(
                self,
                "Terra — Processing failed",
                str(error)
            )

        finally:
            self._set_busy(False)

    def _set_busy(self, busy):
        for button in self.buttons.values():
            button.setDisabled(busy)

        self.drop_area.setDisabled(busy)
