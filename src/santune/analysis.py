from collections import deque

import numpy as np
from scipy.signal import correlate

from .calibration import classify
from .models import Event, Profile, Settings, cents, match

RHYTHMS = (
    "Whole / گرد",
    "Half / سفید",
    "Quarter / سیاه",
    "Eighth / چنگ",
    "Sixteenth / دولاچنگ",
    "Thirty-second / سه‌لاچنگ",
    "Sixty-fourth / چهارلاچنگ",
)


def yin(frame, rate, low, high):
    """FFT-accelerated YIN difference function with lag-dependent energy."""
    x = np.asarray(frame, dtype=float)
    x = x - x.mean()
    size = len(x) // 2
    if size < 4 or not np.any(x):
        return None
    lag = np.arange(min(size - 1, int(np.ceil(rate / low)) + 1) + 1)
    power = np.r_[0.0, np.cumsum(x * x)]
    cross = correlate(x, x[:size], mode="valid", method="fft")[: len(lag)]
    diff = np.maximum(0.0, power[size] + power[size + lag] - power[lag] - 2 * cross)
    score = np.r_[1.0, diff[1:] * lag[1:] / np.maximum(np.cumsum(diff[1:]), 1e-16)]
    first = max(2, int(rate / high))
    dips = (
        np.where(
            (score[1:-1] <= score[:-2])
            & (score[1:-1] < score[2:])
            & (score[1:-1] < 0.23)
        )[0]
        + 1
    )
    dips = dips[dips >= first]
    if not len(dips):
        return None
    k = dips[0]
    a, b, c = score[k - 1 : k + 2]
    period = k + 0.5 * (a - c) / max(a + c - 2 * b, 1e-15)
    hz = rate / period
    return (hz, float(1 - b)) if low <= hz <= high else None


def features(samples, rate, hz):
    x = np.asarray(samples, dtype=float)
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))
    freq = np.fft.rfftfreq(len(x), 1 / rate)
    weight = spec / max(spec.sum(), 1e-12)
    centroid = float(freq @ weight)
    harmonics = [
        float(
            spec[np.abs(freq - n * hz) <= max(rate / len(x), hz * 0.04)].max(initial=0)
        )
        for n in range(1, 7)
    ]
    return {
        "centroid": centroid,
        "bandwidth": float(np.sqrt(((freq - centroid) ** 2) @ weight)),
        "rolloff": float(
            freq[min(len(freq) - 1, np.searchsorted(weight.cumsum(), 0.85))]
        ),
        "flatness": float(np.exp(np.log(spec + 1e-12).mean()) / (spec.mean() + 1e-12)),
        "harmonics": (np.array(harmonics) / max(max(harmonics), 1e-12)).tolist(),
    }


class Engine:
    def __init__(self, settings: Settings, profile: Profile, detector=yin):
        self.s, self.profile, self.detector = settings, profile, detector
        self.events: list[Event] = []
        self.clock = 0
        self.attack: int | None = None
        self.last_attack = -settings.rate
        self.rms = 0.0
        self.noise = min(settings.floor, 0.0004) / 4
        self.gate = settings.floor
        self.tracking = False
        self.quiet_samples = 0
        self.window = int(
            max(0.046 * settings.rate, 2.4 * settings.rate / settings.low)
        )
        self.tail = np.empty(0)
        self.pitches: deque = deque(maxlen=settings.stable_frames)
        self.intervals: deque = deque(maxlen=8)
        self.takes: list = []
        self.last_sound = 0
        self.previous_end = 0
        self.previous_spectrum = None
        self.fluxes: deque = deque(maxlen=24)

    def finalize(self, next_onset=None):
        if not self.events or self.events[-1].event_status == "final":
            return
        event = self.events[-1]
        event.event_status = "final"
        event.acoustic_duration_ms = max(
            0.0, 1000 * (self.last_sound / self.s.rate - event.onset_seconds)
        )
        if next_onset is None:
            return
        interval = next_onset / self.s.rate - event.onset_seconds
        event.inter_onset_interval_ms = 1000 * interval
        self.intervals.append(interval)
        bpm = self.s.bpm
        if self.s.auto_tempo and len(self.intervals) >= 4:
            bpm = 60 / float(np.median(self.intervals))
            while bpm > 180:
                bpm /= 2
            while bpm < 60:
                bpm *= 2
        event.tempo_bpm = bpm
        choices = (240 / bpm) * (0.5 ** np.arange(7))
        idx = int(np.argmin(abs(choices - interval)))
        error = abs(interval / choices[idx] - 1)
        if error <= self.s.tolerance:
            event.quantized_rhythm = RHYTHMS[idx]
            event.estimated_musical_duration_ms = 1000 * choices[idx]
            event.rhythm_confidence = float(1 - error / self.s.tolerance)

    def feed(self, block):
        s = self.s
        x = np.asarray(block, dtype=float) * s.gain
        if not len(x):
            return
        rms = float(np.sqrt(np.mean(x * x)))
        spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)))) / len(x)
        flux = (
            0.0
            if self.previous_spectrum is None
            or len(spec) != len(self.previous_spectrum)
            else float(np.maximum(0, spec - self.previous_spectrum).sum())
        )
        self.previous_spectrum = spec
        minimum = min(s.floor, 0.0004) if s.auto_sensitivity else s.floor
        gate = max(minimum, 3 * self.noise)
        self.gate = gate
        active = rms > gate
        if active:
            self.quiet_samples = 0
        else:
            self.quiet_samples += len(x)
            if self.quiet_samples >= 0.04 * s.rate:
                self.tracking = False
        transient = rms > max(gate, self.rms * s.rise) or (
            len(self.fluxes) > 3
            and flux > max(gate, 4 * np.median(self.fluxes))
            and rms > self.rms * 1.12
        )
        self.fluxes.append(flux)
        if (
            active
            and (transient or (not self.tracking and self.attack is None))
            and self.clock - self.last_attack >= s.rate * s.refractory_ms / 1000
        ):
            self.previous_end = self.last_sound
            self.attack = self.last_attack = self.clock
            self.tail = np.empty(0)
            self.pitches.clear()
        if active:
            self.last_sound = self.clock + len(x)
        else:
            self.noise = 0.98 * self.noise + 0.02 * min(rms, s.floor)
        self.rms = rms
        self.clock += len(x)
        self.tail = np.concatenate((self.tail, x))[-self.window :]
        if self.attack is None or len(self.tail) < self.window:
            return
        if self.clock - self.attack > max(
            0.35 * s.rate, self.window + (s.stable_frames + 1) * s.block
        ):
            self.attack = None
            self.tracking = False
            return
        pitch = self.detector(self.tail, s.rate, s.low, s.high) if active else None
        if pitch is None:
            self.pitches.clear()
            return
        self.pitches.append(pitch)
        if len(self.pitches) < s.stable_frames:
            return
        hz = float(np.median([p[0] for p in self.pitches]))
        if any(abs(cents(p[0], hz)) > 35 for p in self.pitches):
            return
        target, regions = match(hz, self.profile, s.reference)
        if self.events and self.events[-1].event_status == "provisional":
            end = self.last_sound
            self.last_sound = min(self.previous_end, self.attack)
            self.finalize(self.attack)
            self.last_sound = end
        prediction = None
        if len(regions) > 1 and self.takes:
            prediction = classify(
                self.takes, hz, regions, features(self.tail, s.rate, hz)["harmonics"]
            )
        self.events.append(
            Event(
                event_id=len(self.events) + 1,
                onset_seconds=self.attack / s.rate,
                frequency_hz=hz,
                reference_hz=target.hz,
                note=target.name,
                persian_note_name=target.persian,
                octave=target.octave,
                accidental=target.accidental,
                cents_deviation=cents(hz, target.hz),
                pitch_confidence=float(np.mean([p[1] for p in self.pitches])),
                string_region_confidence=prediction[1]
                if prediction
                else (
                    max(0.0, 1 - abs(cents(hz, target.hz)) / 35)
                    if len(regions) == 1
                    else None
                ),
                string_region=prediction[0]
                if prediction
                else regions[0]
                if len(regions) == 1
                else "ambiguous"
                if regions
                else "unknown",
                string_region_candidates=regions,
                tempo_bpm=s.bpm,
            )
        )
        self.attack = None
        self.tracking = True
