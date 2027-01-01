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
    santur_filter: bool = True
    santur_min_hz: float = Field(145, ge=0, le=500)
    koron_cents: float = Field(50, ge=20, le=80)
    auto_sensitivity: bool = True
    wasapi_exclusive: bool = False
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


def solfege(name, octave, accidental=""):
    base = dict(
        zip("CDEFGAB", ("Do", "Re", "Mi", "Fa", "Sol", "La", "Si"), strict=True)
    ).get(name[:1])
    if not base or name[1:] not in ("", "b", "#", "♯", "♭"):
        return f"{name} {octave}"
    mark = (accidental or name[1:]).lower()
    mark = {"♯": "sharp", "#": "sharp", "b": "flat", "♭": "flat"}.get(mark, mark)
    label = f"{base} {mark} {octave}" if mark else f"{base} {octave}"
    if name == "E" and not mark:
        return f"{label} / Fa flat {octave}"
    return label


def match(hz, profile, reference, koron_cents=50):
    if profile.targets:
        target = min(profile.targets, key=lambda t: abs(cents(hz, t.hz)))
        nearby = [t for t in profile.targets if abs(cents(hz, t.hz)) <= 35]
        regions = sorted({t.region for t in nearby})
        if nearby:
            return target, regions
        # Sparse profiles must not force unrelated pitches onto their nearest bridge.
    midi = round(69 + cents(hz, reference) / 100)
    for degree, letter, fa in ((4, "E", "می"), (5, "F", "فا")):
        natural = midi + ((degree - midi + 6) % 12 - 6)
        natural_hz = reference * 2 ** ((natural - 69) / 12)
        offset = cents(hz, natural_hz)
        if abs(offset + koron_cents) < min(abs(offset), abs(offset + 100)):
            return Target(
                id=f"{natural}-koron",
                name=letter,
                persian=fa + " کرن",
                octave=natural // 12 - 1,
                hz=natural_hz * 2 ** (-koron_cents / 1200),
                accidental="koron",
            ), []
    if midi % 12 == 3:
        return Target(
            id=str(midi),
            name="E",
            octave=midi // 12 - 1,
            persian="می بمل",
            accidental="flat",
            hz=reference * 2 ** ((midi - 69) / 12),
        ), []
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
    solfege_label: str = ""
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
