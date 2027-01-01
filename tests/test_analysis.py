import numpy as np
import pytest

from santune.analysis import Engine, yin
from santune.models import Profile, Settings, Target, cents, match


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
    engine = Engine(Settings(), Profile())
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
