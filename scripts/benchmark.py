"""Run from the clone with uv run python scripts/benchmark.py."""

from time import perf_counter, process_time

import numpy as np

from santune.analysis import Engine, yin
from santune.models import Profile, Settings, cents
from santune.session import Session


def main():
    rate = 48000
    t = np.arange(4096) / rate
    errors = []
    for hz in (80, 110, 220, 440, 880, 1760):
        for a in (1, 0.12):
            signal = (
                a * np.sin(2 * np.pi * hz * t)
                + np.sin(4 * np.pi * hz * t)
                + 0.5 * np.sin(6 * np.pi * hz * t)
            )
            pitch = yin(signal, rate, 65, 2000)
            if pitch:
                errors.append(abs(cents(pitch[0], hz)))
    engine = Engine(Settings(), Profile())
    beat = np.arange(24000) / rate
    data = np.tile(0.7 * np.sin(2 * np.pi * 440 * beat) * np.exp(-7 * beat), 24)
    latency = []
    wall, cpu = perf_counter(), process_time()
    for i in range(0, len(data), 512):
        count = len(engine.events)
        engine.feed(data[i : i + 512])
        if len(engine.events) > count:
            latency.append(
                1000 * (engine.clock / rate - engine.events[-1].onset_seconds)
            )
    engine.finalize()
    elapsed = perf_counter() - wall
    print(
        f"12 s replay: {len(engine.events)}/24 events, {elapsed:.3f} s wall, {process_time() - cpu:.3f} s CPU"
    )
    print(
        f"Pitch: {len(errors)}/12 estimates, median {np.median(errors):.2f} cents, max {max(errors):.2f} cents"
    )
    print(f"Provisional event: median {np.median(latency):.1f} ms of input")
    if len(engine.events) == 24:
        print(
            f"Max onset error: {max(abs(e.onset_seconds - i * 0.5) for i, e in enumerate(engine.events)) * 1000:.1f} ms"
        )
    print(
        f"Quarter notes: {sum((e.quantized_rhythm or '').startswith('Quarter') for e in engine.events)}/23 intervals"
    )
    s = Session(Settings(), Profile())
    block = np.zeros((512, 1), dtype=np.float32)
    for _ in range(1000):
        s.callback(block, 512, None, False)
        s.queue.get_nowait()
    print(f"Mock callback maximum: {s.callback_max_ms:.3f} ms, {s.overflows} overruns")


if __name__ == "__main__":
    main()
