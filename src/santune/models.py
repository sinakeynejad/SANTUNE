from math import log2
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Region = Literal["yellow", "white", "behind", "unknown"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Settings(Model):
    rate: int = Field(48000, ge=16000, le=96000)
    block: int = Field(512, ge=128, le=4096)
    gain: float = Field(1, gt=0, le=16)
    floor: float = Field(0.008, gt=0, lt=1)
    auto_sensitivity: bool = True
    low: float = Field(65, ge=40)
    high: float = Field(2000, le=5000)
    reference: float = Field(440, ge=400, le=480)
    bpm: float = Field(120, ge=20, le=400)
    auto_tempo: bool = False
    tolerance: float = Field(0.25, gt=0, le=0.5)
    rise: float = Field(1.65, gt=1)
    refractory_ms: float = Field(55, ge=15, le=300)
    stable_frames: int = Field(2, ge=1, le=5)

    @model_validator(mode="after")
    def range_valid(self):
        if self.low >= self.high:
            raise ValueError("Pitch range must be increasing")
        return self


class Target(Model):
    id: str
    name: str
    octave: int
    persian: str
    hz: float = Field(gt=0)
    accidental: str = ""
    bridge: str = ""
    region: Region = "unknown"


class Profile(Model):
    name: str = "Generic chromatic"
    instrument: str = "generic"
    bridges: int | None = Field(None, gt=0)
    reference: float = Field(440, gt=0)
    tuning: str = "12-TET"
    dastgah: str | None = None
    calibration: dict = Field(default_factory=dict)
    targets: list[Target] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique(self):
        if len({t.id for t in self.targets}) != len(self.targets):
            raise ValueError("Each target needs a distinct ID")
        return self


def cents(measured, reference):
    return 1200 * log2(measured / reference)


def match(hz, profile, reference):
    if profile.targets:
        target = min(profile.targets, key=lambda t: abs(cents(hz, t.hz)))
        nearby = [t for t in profile.targets if abs(cents(hz, t.hz)) <= 35]
        regions = sorted({t.region for t in nearby})
        return target, regions
    midi = round(69 + cents(hz, reference) / 100)
    name = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][midi % 12]
    persian = [
        "دو",
        "دو♯",
        "ر",
        "ر♯",
        "می",
        "فا",
        "فا♯",
        "سل",
        "سل♯",
        "لا",
        "لا♯",
        "سی",
    ][midi % 12]
    return Target(
        id=str(midi),
        name=name,
        persian=persian,
        octave=midi // 12 - 1,
        hz=reference * 2 ** ((midi - 69) / 12),
        accidental=name[1:],
    ), []


class Event(Model):
    event_id: int
    onset_seconds: float
    frequency_hz: float
    reference_hz: float
    note: str
    persian_note_name: str
    octave: int
    accidental: str
    cents_deviation: float
    pitch_confidence: float
    string_region: str
    string_region_candidates: list[str]
    string_region_confidence: float | None = None
    inter_onset_interval_ms: float | None = None
    acoustic_duration_ms: float | None = None
    estimated_musical_duration_ms: float | None = None
    quantized_rhythm: str | None = None
    rhythm_confidence: float | None = None
    tempo_bpm: float
    event_status: str = "provisional"
