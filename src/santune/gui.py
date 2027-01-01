import json
from pathlib import Path
from threading import Thread
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen

from .analysis import RHYTHMS, features
from .models import Profile, Settings, solfege
from .session import Session, inputs, wav_blocks


class Staff(W.QWidget):
    def __init__(self):
        super().__init__()
        self.events = []
        self.setMinimumHeight(115)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor("#819499"))
        base = self.height() // 2 + 16
        for i in range(5):
            p.drawLine(12, base - i * 8, self.width() - 12, base - i * 8)
        for i, e in enumerate(self.events[-max(1, (self.width() - 60) // 44) :]):
            degree = "CDEFGAB".find(e.note[:1])
            if degree < 0:
                continue
            step = (e.octave - 4) * 7 + degree - 2
            x, y = 36 + i * 44, base - 4 * step
            p.setPen(QPen(QColor("#87daca"), 2))
            for j in range(10, step + 1, 2):
                p.drawLine(x - 8, base - j * 4, x + 8, base - j * 4)
            for j in range(-2, step - 1, -2):
                p.drawLine(x - 8, base - j * 4, x + 8, base - j * 4)
            r = (
                RHYTHMS.index(e.quantized_rhythm)
                if e.quantized_rhythm in RHYTHMS
                else -1
            )
            p.setBrush(QColor("#87daca") if r >= 2 else Qt.BrushStyle.NoBrush)
            p.drawEllipse(x - 5, y - 3, 10, 6)
            if r >= 1:
                p.drawLine(x + 5, y, x + 5, y - 21)
            for j in range(max(0, r - 2)):
                p.drawLine(x + 5, y - 21 + j * 4, x + 12, y - 16 + j * 4)
            if r < 0:
                p.drawText(x + 8, y + 4, "?")
            if e.accidental:
                p.drawText(x - 25, y, e.accidental)


class Window(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Santune · Intelligent Santur Audio Analysis")
        self.resize(1080, 820)
        self.prefs = QSettings("Santune", "Santune")
        self.session: Session | None = None
        self.calibration = None
        self.cal_worker = None
        self.cal_result = ""
        self.last_count = 0
        self.profile = Profile()
        self.tabs = W.QTabWidget()
        self.setCentralWidget(self.tabs)
        self.dashboard = W.QWidget()
        self.tabs.addTab(self.dashboard, "Transcription")
        layout = W.QVBoxLayout(self.dashboard)
        controls = W.QHBoxLayout()
        layout.addLayout(controls)
        self.device = W.QComboBox()
        self.device.addItem("Default microphone", None)
        try:
            for idx, name in inputs():
                self.device.addItem(name, idx)
        except (OSError, RuntimeError) as exc:
            self.statusBar().showMessage(str(exc))
        saved = self.prefs.value("device", "")
        index = self.device.findText(saved)
        if index < 0 and saved:
            index = self.device.findText(saved + " · ", Qt.MatchFlag.MatchStartsWith)
        self.device.setCurrentIndex(max(0, index))
        self.device.setMinimumContentsLength(22)
        self.device.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        controls.addWidget(self.device, 1)

        def button(row, title, action):
            b = W.QPushButton(title)
            b.clicked.connect(action)
            row.addWidget(b)
            return b

        self.listen = button(controls, "Listen", lambda: self.start())
        self.stop = button(controls, "Stop", self.stop_session)
        self.replay = button(controls, "Replay WAV", self.open_wav)
        self.record = W.QCheckBox("Save audio (.wav)")
        self.record.setToolTip(
            "Select before Listen. Export session only saves measurements."
        )
        controls.addWidget(self.record)
        self.note = W.QLabel("—")
        self.note.setStyleSheet("font-size:36px;color:#93dfce;font-weight:600")
        layout.addWidget(self.note)
        self.details = W.QLabel("Ready")
        layout.addWidget(self.details)
        self.level = W.QLabel()
        layout.addWidget(self.level)
        plots = W.QHBoxLayout()
        layout.addLayout(plots)
        self.curves = []
        for title in ("Waveform · samples", "Spectrum · Hz"):
            plot = pg.PlotWidget(title=title, background="#152126")
            plot.setMaximumHeight(135)
            self.curves.append(plot.plot(pen="#78cabb"))
            plots.addWidget(plot)
        self.staff = Staff()
        layout.addWidget(self.staff)
        self.table = W.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Time · s", "Pitch", "Hz", "Rhythm", "IOI · ms", "Region", "Confidence"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            W.QHeaderView.ResizeMode.Stretch
        )
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self.inspect)
        layout.addWidget(self.table)
        actions = W.QHBoxLayout()
        layout.addLayout(actions)
        self.pause = W.QCheckBox("Pause display")
        actions.addWidget(self.pause)
        actions.addStretch()
        self.clear_btn = button(actions, "Clear", self.clear)
        self.export_btn = button(actions, "Export session", self.export)
        settings = W.QWidget()
        self.tabs.addTab(settings, "Settings")
        form = W.QFormLayout(settings)
        self.profile_label = W.QLabel()
        form.addRow("Instrument profile", self.profile_label)
        button(form, "Load profile JSON", self.load_profile)
        self.fields = {}
        try:
            cfg = Settings.model_validate_json(self.prefs.value("settings", "{}"))
        except ValueError:
            cfg = Settings()
        for key, value in cfg.model_dump().items():
            field = (
                W.QCheckBox() if isinstance(value, bool) else W.QLineEdit(str(value))
            )
            if isinstance(field, W.QCheckBox):
                field.setChecked(value)
            self.fields[key] = field
            form.addRow(
                {
                    "rate": "Sample rate · Hz",
                    "block": "Block size · samples",
                    "floor": "Noise threshold · RMS",
                    "rise": "Onset energy ratio",
                    "low": "Lowest pitch · Hz",
                    "wasapi_exclusive": "WASAPI exclusive (Windows only)",
                    "high": "Highest pitch · Hz",
                    "reference": "Chromatic A4 · Hz",
                    "tolerance": "Rhythm tolerance · fraction",
                }.get(key, key.replace("_", " ").capitalize()),
                field,
            )
        self.cal_tab = W.QWidget()
        self.tabs.addTab(self.cal_tab, "Calibration")
        cal = W.QFormLayout(self.cal_tab)
        self.target = W.QComboBox()
        cal.addRow("Target · region · bridge", self.target)
        self.cal_button = button(cal, "Record labeled take", self.start_cal)
        button(cal, "Finish take", self.stop_session)
        self.cal_review = W.QPlainTextEdit()
        self.cal_review.setReadOnly(True)
        cal.addRow("Saved takes", self.cal_review)
        button(cal, "Review calibration folder", self.review)
        self.recording_session = uuid4().hex
        self.cal_folder = None
        path = self.prefs.value("profile", "")
        if path:
            try:
                self.profile = Profile.model_validate_json(
                    Path(path).read_text(encoding="utf-8-sig")
                )
            except (ValueError, OSError) as exc:
                self.statusBar().showMessage(f"Using generic chromatic profile: {exc}")
        self.refresh_profile()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(80)

    def refresh_profile(self):
        self.profile_label.setText(self.profile.name)
        self.target.clear()
        for t in self.profile.targets:
            self.target.addItem(
                f"{solfege(t.name, t.octave, t.accidental)} · {t.region} · {t.bridge}",
                t.id,
            )

    def load_profile(self):
        path = W.QFileDialog.getOpenFileName(
            self, "Open instrument profile", "", "JSON (*.json)"
        )[0]
        if path:
            try:
                self.profile = Profile.model_validate_json(
                    Path(path).read_text(encoding="utf-8-sig")
                )
            except (ValueError, OSError) as exc:
                W.QMessageBox.warning(self, "Profile", str(exc))
                return
            self.prefs.setValue("profile", path)
            self.refresh_profile()

    def open_wav(self):
        path = W.QFileDialog.getOpenFileName(
            self, "Replay recording", "", "WAV (*.wav)"
        )[0]
        if path:
            self.start(replay=path)

    def start_cal(self):
        folder = W.QFileDialog.getExistingDirectory(self, "Select calibration folder")
        if folder:
            self.cal_folder = Path(folder)
            self.start(
                record=self.cal_folder / f"{uuid4().hex}.wav",
                label=self.target.currentData(),
            )

    def review(self):
        folder = W.QFileDialog.getExistingDirectory(self, "Review calibration folder")
        if folder:
            self.cal_folder = Path(folder)
            self.cal_review.setPlainText(
                "\n".join(p.name for p in sorted(self.cal_folder.glob("*.json")))
            )

    def start(self, replay=None, record=None, label=None):
        if self.session and self.session.is_alive():
            return
        try:
            cfg = Settings.model_validate(
                {
                    k: v.isChecked() if isinstance(v, W.QCheckBox) else v.text()
                    for k, v in self.fields.items()
                }
            )
        except ValueError as exc:
            W.QMessageBox.warning(self, "Settings", str(exc))
            return
        if not replay and record is None and self.record.isChecked():
            record = W.QFileDialog.getSaveFileName(
                self, "Record input", "", "WAV (*.wav)"
            )[0]
            if not record:
                return
        self.prefs.setValue("settings", cfg.model_dump_json())
        self.prefs.setValue("device", self.device.currentText())
        self.calibration = label
        self.session = Session(
            cfg, self.profile, self.device.currentData(), replay, record
        )
        self.last_count = 0
        self.table.setRowCount(0)
        self.note.setText("—")
        self.details.setText(self.profile.name)
        self.staff.events = []
        self.staff.update()
        self.session.cal_folder = self.cal_folder
        self.session.start()
        self.refresh()

    def stop_session(self):
        if self.session:
            self.session.stop_requested.set()

    def save_take(self, s, label):
        try:
            path = Path(s.record)
            rate, blocks = wav_blocks(path, 4096)
            target = next(t for t in s.engine.profile.targets if t.id == label)
            measurements = [
                features(x, rate, target.hz)
                for x in blocks
                if len(x) >= 1024 and np.std(x) > s.engine.s.floor
            ]
            path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "target": target.model_dump(),
                        "profile": s.engine.profile.name,
                        "started": s.started,
                        "recording_session": self.recording_session,
                        "wav": path.name,
                        "features": measurements,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.cal_result = f"{solfege(target.name, target.octave, target.accidental)} · {target.region} · {path.name} · {len(measurements)} frames"
        except (OSError, ValueError) as exc:
            self.cal_result = str(exc)

    def refresh(self):
        s = self.session
        live = bool(s and s.is_alive())
        busy = live or bool(self.cal_worker and self.cal_worker.is_alive())
        for widget in (
            self.listen,
            self.device,
            self.replay,
            self.tabs.widget(1),
            self.record,
        ):
            widget.setEnabled(not busy)
        self.cal_button.setEnabled(not busy and self.target.count() > 0)
        self.stop.setEnabled(live)
        self.export_btn.setEnabled(bool(s) and not busy)
        self.clear_btn.setEnabled(bool(s) and not busy)
        if not s:
            return
        if self.calibration and not live:
            if not s.error:
                self.cal_worker = Thread(
                    target=self.save_take, args=(s, self.calibration)
                )
                self.cal_worker.start()
            self.calibration = None
        if self.cal_result:
            self.cal_review.appendPlainText(self.cal_result)
            self.cal_result = ""
        self.statusBar().showMessage(
            s.error
            or ("Analyzing" if live else "Stopped") + f" · {s.overflows} overruns"
        )
        if self.pause.isChecked():
            return
        self.level.setText(
            f"Input {20 * np.log10(max(s.peak, 1e-6)):.0f} dBFS   "
            + ("CLIPPING" if s.peak >= 0.99 else "")
        )
        if s.silent_samples >= s.engine.s.rate:
            self.level.setText(
                "Near-zero audio · If you are playing, check the microphone and disable voice noise suppression."
            )
        x = s.latest
        self.curves[0].setData(x)
        self.curves[1].setData(
            np.fft.rfftfreq(len(x), 1 / s.engine.s.rate),
            np.abs(np.fft.rfft(x * np.hanning(len(x)))),
        )
        events = s.engine.events
        count = len(events)
        if not count:
            if live:
                if s.peak == 0:
                    self.details.setText(
                        "No input signal · Check microphone selection and Windows microphone access"
                    )
                elif s.engine.rms <= s.engine.gate:
                    self.details.setText(
                        "Below detection threshold · Move closer or increase Gain in Settings"
                    )
                else:
                    self.details.setText(
                        "Signal received · Waiting for a clear strike and stable pitch"
                    )
            return
        e = events[count - 1]
        self.note.setText(f"{e.solfege_label}   {e.persian_note_name}")
        self.details.setText(
            f"{e.frequency_hz:.1f} Hz   ·   Target {e.reference_hz:.1f} Hz   ·   {e.cents_deviation:+.1f} cents   ·   {e.string_region}   ·   {e.tempo_bpm:.0f} BPM"
        )
        self.table.setRowCount(count)
        for i in range(max(0, self.last_count - 1), count):
            ev = events[i]
            values = [
                f"{ev.onset_seconds:.3f}",
                ev.solfege_label,
                f"{ev.frequency_hz:.1f}",
                ev.quantized_rhythm or "—",
                f"{ev.inter_onset_interval_ms:.0f}"
                if ev.inter_onset_interval_ms
                else "—",
                ev.string_region,
                f"{ev.pitch_confidence:.2f}",
            ]
            for col, value in enumerate(values):
                self.table.setItem(i, col, W.QTableWidgetItem(value))
        if count != self.last_count:
            self.table.scrollToBottom()
        self.last_count = count
        self.staff.events = [e for e in events[-25:] if e.event_status == "final"]
        self.staff.update()

    def inspect(self, row, col):
        W.QMessageBox.information(
            self,
            "Event measurements",
            self.session.engine.events[row].model_dump_json(indent=2),
        )

    def clear(self):
        self.session = None
        self.table.setRowCount(0)
        self.staff.events = []
        self.staff.update()
        self.note.setText("—")
        self.details.setText("Ready")
        self.level.clear()
        for curve in self.curves:
            curve.clear()
        self.statusBar().clearMessage()

    def export(self):
        path = W.QFileDialog.getSaveFileName(
            self, "Export transcription", "", "JSON (*.json);;CSV (*.csv)"
        )[0]
        if path:
            try:
                self.session.export(path)
            except (ValueError, OSError) as exc:
                W.QMessageBox.warning(self, "Export", str(exc))

    def closeEvent(self, event):
        self.stop_session()
        if self.session:
            self.session.join()
        if self.calibration and self.session and not self.session.error:
            self.save_take(self.session, self.calibration)
        if self.cal_worker:
            self.cal_worker.join()
        event.accept()
