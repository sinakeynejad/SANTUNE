import csv
import json
import wave
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event as Flag
from threading import Thread
from time import perf_counter

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

from .analysis import Engine
from .calibration import load_takes
from .models import Event, Settings


def inputs():
    hosts = sd.query_hostapis()
    return [
        (i, f"{d['name']} · {hosts[d['hostapi']]['name']}")
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"]
    ]


def input_options(device, settings):
    if not settings.wasapi_exclusive:
        return {"channels": 1}
    info = sd.query_devices(device, "input")
    if sd.query_hostapis(info["hostapi"])["name"] != "Windows WASAPI":
        raise ValueError(
            "Select a Windows WASAPI microphone or turn off WASAPI exclusive."
        )
    # Hardware often exposes a stereo endpoint. The callback reads channel one.
    return {
        "channels": min(2, info["max_input_channels"]),
        "extra_settings": sd.WasapiSettings(exclusive=True),
    }


def wav_blocks(path, block):
    rate, data = wavfile.read(path)
    if data.dtype.kind == "u":
        data = (data.astype(float) - 128) / 128
    elif data.dtype.kind == "i":
        data = data.astype(float) / (-float(np.iinfo(data.dtype).min))
    if data.ndim == 2:
        data = data.mean(axis=1)
    if not np.isfinite(data).all():
        raise ValueError("WAV contains non-finite samples")
    return rate, (data[i : i + block] for i in range(0, len(data), block))


class Session(Thread):
    def __init__(self, settings, profile, device=None, replay=None, record=None):
        super().__init__()
        self.engine = Engine(settings, profile)
        self.device, self.replay, self.record = device, replay, record
        self.cal_folder = None
        self.stop_requested = Flag()
        self.queue: Queue = Queue(maxsize=32)
        self.overflows = 0
        self.callback_max_ms = 0.0
        self.received = 0
        self.latest = np.zeros(settings.block)
        self.peak = 0.0
        self.silent_samples = 0
        self.longest_silence = 0
        self.error = ""
        self.started = datetime.now(UTC).isoformat()
        self.finished = None

    def callback(self, data, frames, timing, status):
        start = perf_counter()
        offset = self.received
        self.received += frames
        if status:
            self.overflows += 1
        try:
            self.queue.put_nowait((offset, data[:, 0].copy()))
        except Full:
            self.overflows += 1
        self.callback_max_ms = max(
            self.callback_max_ms, (perf_counter() - start) * 1000
        )

    def consume(self, x, writer):
        self.latest = x
        self.peak = float(np.max(np.abs(x), initial=0))
        if self.peak <= 1 / 32768:
            self.silent_samples += len(x)
            self.longest_silence = max(self.longest_silence, self.silent_samples)
        else:
            self.silent_samples = 0
        self.engine.feed(x)
        if writer:
            writer.writeframesraw((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    def run(self):
        try:
            with ExitStack() as stack:
                s = self.engine.s
                blocks = None
                if self.replay:
                    rate, blocks = wav_blocks(self.replay, s.block)
                    self.engine = Engine(
                        Settings(**(s.model_dump() | {"rate": rate})),
                        self.engine.profile,
                    )
                    s = self.engine.s
                if self.cal_folder:
                    self.engine.takes = load_takes(self.cal_folder, self.engine.profile)
                writer = None
                if self.record:
                    writer = stack.enter_context(wave.open(str(self.record), "wb"))
                    writer.setparams((1, 2, s.rate, 0, "NONE", ""))
                if blocks is not None:
                    for x in blocks:
                        if self.stop_requested.is_set():
                            break
                        self.consume(x, writer)
                else:
                    stream = stack.enter_context(
                        sd.InputStream(
                            device=self.device,
                            **input_options(self.device, s),
                            samplerate=s.rate,
                            blocksize=s.block,
                            dtype="float32",
                            callback=self.callback,
                        )
                    )
                    while not self.stop_requested.is_set():
                        try:
                            offset, x = self.queue.get(timeout=0.15)
                        except Empty:
                            if not stream.active:
                                raise RuntimeError("Input device disconnected")
                            continue
                        if offset != self.engine.clock:
                            self.engine.finalize()
                            self.engine.attack = None
                            self.engine.rms = 0
                            self.engine.clock = offset
                        self.consume(x, writer)
        except (
            OSError,
            ValueError,
            RuntimeError,
            sd.PortAudioError,
            wave.Error,
            EOFError,
        ) as exc:
            self.error = str(exc)
        finally:
            self.engine.finalize()
            self.finished = datetime.now(UTC).isoformat()

    def export(self, path):
        if self.is_alive():
            raise ValueError("Stop listening before exporting")
        path = Path(path)
        metadata = {
            "version": "0.1.0",
            "started": self.started,
            "finished": self.finished,
            "profile": self.engine.profile.model_dump(),
            "settings": self.engine.s.model_dump(),
            "source": str(self.replay or self.device or "default"),
            "overflows": self.overflows,
            "analysis_counts": dict(self.engine.diagnostics),
            "longest_near_zero_seconds": self.longest_silence / self.engine.s.rate,
            "error": self.error,
        }
        rows = [e.model_dump() for e in self.engine.events]
        with path.open(
            "w",
            encoding="utf-8-sig" if path.suffix.lower() == ".csv" else "utf-8",
            newline="",
        ) as f:
            if path.suffix.lower() == ".csv":
                writer = csv.DictWriter(f, fieldnames=["session", *Event.model_fields])
                writer.writeheader()
                for row in rows:
                    row["string_region_candidates"] = json.dumps(
                        row["string_region_candidates"]
                    )
                    writer.writerow(
                        {"session": json.dumps(metadata, ensure_ascii=False), **row}
                    )
            else:
                json.dump({**metadata, "events": rows}, f, indent=2, ensure_ascii=False)
