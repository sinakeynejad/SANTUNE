import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from santune.gui import Window


def test_dashboard(monkeypatch):
    monkeypatch.setattr("santune.gui.inputs", lambda: [(1, "Test input")])
    app = QApplication.instance() or QApplication([])
    window = Window()
    window.show()
    app.processEvents()
    assert window.device.findText("Test input") >= 0
    assert window.tabs.count() == 3
    window.refresh()
    assert not window.stop.isEnabled()
    window.close()
