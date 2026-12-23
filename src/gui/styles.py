STYLE = """
QWidget {
    background-color: #17191c;
    color: #e8e9eb;
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 13px;
}

QMainWindow {
    background-color: #17191c;
}

QFrame#DropArea {
    background-color: #1d2024;
    border: 1px dashed #555a62;
    border-radius: 12px;
}

QFrame#DropArea[dragging="true"] {
    border: 1px solid #d9a56d;
    background-color: #242323;
}

QLabel#Logo {
    color: #f1f1f0;
    font-size: 25px;
    font-weight: 600;
    letter-spacing: 2px;
}

QLabel#Subtitle {
    color: #858b94;
    font-size: 10px;
    letter-spacing: 1px;
}

QLabel#DropTitle {
    color: #f0f0ef;
    font-size: 15px;
    font-weight: 600;
}

QLabel#Muted {
    color: #9298a1;
}

QLabel#ImageCount {
    color: #e8e9eb;
    font-size: 19px;
    font-weight: 600;
    padding-top: 5px;
}

QPlainTextEdit#ActivityLog {
    background-color: #1d2024;
    border: 1px solid #343941;
    border-radius: 8px;
    color: #bfc3c9;
    font-family: Menlo, monospace;
    font-size: 11px;
    padding: 8px;
}

QPushButton {
    background-color: #292d33;
    border: 1px solid #343941;
    border-radius: 9px;
    color: #eeeeed;
    text-align: left;
    padding: 17px;
    font-size: 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #343940;
    border-color: #d9a56d;
}

QPushButton:pressed {
    background-color: #24282d;
}

QPushButton:disabled {
    color: #686e77;
    background-color: #22252a;
    border-color: #2c3036;
}

QLabel#ButtonDescription {
    color: #9298a1;
    font-size: 11px;
    font-weight: normal;
}

QLabel#Status {
    color: #9298a1;
    font-size: 11px;
}

QDialog {
    background-color: #17191c;
}

QScrollArea {
    border: none;
    background: #17191c;
}
"""
