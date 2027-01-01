import numpy as np
import pytest

from santune.analysis import Engine, yin
from santune.models import Profile, Settings, Target, cents, match


@pytest.mark.parametrize(
    "midi,label",
    [
        (51, "Mi flat 3"),
        (51.5, "Mi koron 3"),
        (63.5, "Mi koron 4"),
        (64.5, "Fa koron 4"),
        (65, "Fa 4"),
        (64, "Mi 4 / Fa flat 4"),
    ],
)
def test_hammer_pitch(midi, label):
    t = np.arange(14400) / 48000
    phase = 2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t
    x = (
        0.3
        * np.exp(-6 * t)
        * (0.23 * np.sin(phase) + np.sin(2 * phase) + 0.5 * np.sin(3 * phase))
    )
    engine = Engine(Settings(), Profile())
    for i in range(0, len(x), 512):
        engine.feed(x[i : i + 512])
    assert [e.solfege_label for e in engine.events] == [label]


def test_speech_like_glide():
    t = np.arange(24000) / 48000
    phase = 2 * np.pi * (130 * t + 100 * t * t)
    x = 0.15 * np.sin(2 * np.pi * t) ** 2 * (np.sin(phase) + 0.6 * np.sin(3 * phase))
    engine = Engine(Settings(), Profile())
    for i in range(0, len(x), 512):
        engine.feed(x[i : i + 512])
    assert not engine.events


@pytest.mark.parametrize("freq", [80, 220, 440.7, 988, 1760])
@pytest.mark.parametrize("amps", [(1, 0, 0), (0.12, 1, 0.5)])
def test_pitch(freq, amps):
    t = np.arange(4096) / 48000
    x = sum(a * np.sin(2 * np.pi * t * freq * i) for i, a in enumerate(amps, 1))
    result = yin(x, 48000, 65, 2000)
    assert result and abs(cents(result[0], freq)) < 10


def test_strikes():
    engine = Engine(Settings(), Profile())
    t = np.arange(24000) / 48000
    x = np.tile(0.6 * np.sin(2 * np.pi * 440 * t) * np.exp(-8 * t), 4)
    for i in range(0, len(x), 512):
        engine.feed(x[i : i + 512])
    engine.finalize()
    assert len(engine.events) == 4
    assert all(e.note == "A" and e.octave == 4 for e in engine.events)
    assert all(e.quantized_rhythm.startswith("Quarter") for e in engine.events[:-1])
    assert engine.events[-1].quantized_rhythm is None


def test_quiet_gradual_note_after_noise():
    engine = Engine(Settings(santur_filter=False), Profile())
    t = np.arange(48000) / 48000
    noise = np.random.default_rng(11).normal(0, 0.00005, len(t))
    x = noise + 0.003 * np.clip((t - 0.2) / 0.25, 0, 1) * np.sin(2 * np.pi * 440 * t)
    for i in range(0, len(x), 512):
        engine.feed(x[i : i + 512])
    assert [event.note for event in engine.events] == ["A"]


def test_noise_and_ambiguity():
    rng = np.random.default_rng(10)
    engine = Engine(Settings(), Profile())
    for _ in range(40):
        engine.feed(0.003 * rng.normal(size=512))
    assert not engine.events
    target = Target(
        id="a",
        name="E",
        octave=4,
        persian="می",
        hz=321,
        accidental="koron",
        region="yellow",
    )
    profile = Profile(
        targets=[target, target.model_copy(update={"id": "b", "region": "white"})]
    )
    assert match(321, profile, 440) == (target, ["white", "yellow"])
    with pytest.raises(ValueError):
        Settings(low=600, high=500)


def test_low_pitch_filter_and_slow_ringing():
    t = np.arange(24000) / 48000
    for freq in (114, 124, 136.3, 155.56, 205, 331.64):
        engine = Engine(Settings(), Profile())
        signal = 0.15 * np.sin(2 * np.pi * freq * t) * np.exp(-0.25 * t)
        for i in range(0, len(signal), 512):
            engine.feed(signal[i : i + 512])
        if freq < 145:
            assert not engine.events
            assert engine.diagnostics["below_santur_range_frames"]
        else:
            assert len(engine.events) == 1
            assert abs(cents(engine.events[0].frequency_hz, freq)) < 10


def test_low_voice_glide_and_short_vowel():
    t = np.arange(14400) / 48000
    for phase, envelope in [
        (2 * np.pi * (128 * t + 64 * t * t), np.exp(-3 * t)),
        (2 * np.pi * 146 * t, np.exp(-6 * t) * (t < 0.105)),
    ]:
        engine = Engine(Settings(), Profile())
        x = 0.2 * np.sin(phase) * envelope
        for i in range(0, len(x), 512):
            engine.feed(x[i : i + 512])
        assert not engine.events
