import csv
import json

import numpy as np
from scipy.io import wavfile

from santune.models import Profile, Settings
from santune.session import Session


def test_replay_exports_and_record(tmp_path):
    wav = tmp_path / "input.wav"
    x = (30000 * np.sin(2 * np.pi * 440 * np.arange(10000) / 48000)).astype(np.int16)
    wavfile.write(wav, 48000, x)
    session = Session(
        Settings(santur_filter=False),
        Profile(),
        replay=wav,
        record=tmp_path / "copy.wav",
    )
    session.start()
    session.join(5)
    assert not session.is_alive() and not session.error
    assert session.engine.events[0].note == "A"
    for ext in ("csv", "json"):
        session.export(tmp_path / f"session.{ext}")
    assert (
        json.loads((tmp_path / "session.json").read_text())["events"][0]["event_status"]
        == "final"
    )
    with (tmp_path / "session.csv").open(encoding="utf-8-sig") as f:
        assert next(csv.DictReader(f))["note"] == "A"


def test_callback_overflow():
    session = Session(Settings(), Profile())
    x = np.ones((512, 1), dtype=np.float32)
    for _ in range(35):
        session.callback(x, 512, None, False)
    assert session.queue.qsize() == 32 and session.overflows == 3


def test_capture_diagnostics_and_exclusive_mode(monkeypatch):
    import pytest

    from santune.session import input_options, sd

    session = Session(Settings(), Profile())
    for _ in range(100):
        session.consume(np.zeros(512), None)
    session.consume(np.ones(512) * 0.1, None)
    assert session.longest_silence == 51200
    assert session.silent_samples == 0
    assert input_options(None, Settings()) == {"channels": 1}
    settings = Settings(wasapi_exclusive=True)
    monkeypatch.setattr(
        sd, "query_devices", lambda *args: {"hostapi": 1, "max_input_channels": 2}
    )
    monkeypatch.setattr(sd, "query_hostapis", lambda idx: {"name": "MME"})
    with pytest.raises(ValueError, match="WASAPI"):
        input_options(1, settings)
    monkeypatch.setattr(sd, "query_hostapis", lambda idx: {"name": "Windows WASAPI"})
    monkeypatch.setattr(sd, "WasapiSettings", lambda exclusive: exclusive)
    assert input_options(1, settings) == {"channels": 2, "extra_settings": True}
