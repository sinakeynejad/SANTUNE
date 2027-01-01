import sys

from PySide6.QtWidgets import QApplication

from .gui import Window


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(
        "QWidget {background:#132126;color:#e3eeee} QPushButton,QComboBox,QLineEdit {background:#23363a;padding:5px;border:1px solid #415656;border-radius:3px} QPushButton:disabled {color:#839292} QHeaderView::section {background:#23363a;padding:4px}"
    )
    window = Window()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
