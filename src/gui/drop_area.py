
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class DropArea(QFrame):
    files_changed = Signal(list)

    IMAGE_EXTENSIONS = {
        ".arw",
        ".cr2",
        ".nef",
        ".jpg",
        ".jpeg",
        ".png",
    }

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setObjectName("DropArea")
        self.setAcceptDrops(True)

        self.files = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 28, 20, 28)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignCenter)

        self.icon_label = QLabel("＋")
        self.icon_label.setStyleSheet(
            "color: #d9a56d; font-size: 34px;"
        )
        self.icon_label.setAlignment(Qt.AlignCenter)

        self.title_label = QLabel(
            "Drop your photographs here"
        )
        self.title_label.setObjectName("DropTitle")
        self.title_label.setAlignment(Qt.AlignCenter)

        self.detail_label = QLabel(
            "RAW: ARW · CR2 · NEF     JPG · PNG"
        )
        self.detail_label.setObjectName("Muted")
        self.detail_label.setAlignment(Qt.AlignCenter)

        self.count_label = QLabel("No images loaded")
        self.count_label.setObjectName("ImageCount")
        self.count_label.setAlignment(Qt.AlignCenter)

        layout.addWidget(self.icon_label)
        layout.addWidget(self.title_label)
        layout.addWidget(self.detail_label)
        layout.addSpacing(5)
        layout.addWidget(self.count_label)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

            self.setProperty("dragging", True)
            self.style().unpolish(self)
            self.style().polish(self)
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event):
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)

        paths = []

        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())

            if path.is_dir():
                paths.extend(self._images_in_folder(path))

            elif (
                path.is_file()
                and path.suffix.lower() in self.IMAGE_EXTENSIONS
            ):
                paths.append(path)

        unique_paths = sorted({
            str(path.resolve())
            for path in paths
        })

        self.set_files([
            Path(path) for path in unique_paths
        ])

        event.acceptProposedAction()

    def _images_in_folder(self, folder):
        return [
            path
            for path in folder.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower() in self.IMAGE_EXTENSIONS
                and not path.name.startswith(".")
            )
        ]

    def set_files(self, files):
        self.files = sorted(
            files,
            key=lambda path: str(path).lower()
        )

        count = len(self.files)

        self.count_label.setText(
            f"{count} image{'s' if count != 1 else ''} loaded"
            if count else "No images loaded"
        )

        self.files_changed.emit(self.files)
