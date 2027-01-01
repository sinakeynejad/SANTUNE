import json

import numpy as np

from santune.calibration import classify, load_takes
from santune.models import Profile, Target


def test_instrument_specific_session_validation(tmp_path):
    targets = [
        Target(id=r, region=r, hz=440, name="A", octave=4, persian="لا")
        for r in ("yellow", "white")
    ]
    profile = Profile(name="Test", targets=targets)
    for group in ("first", "second"):
        for i, t in enumerate(targets):
            row = {
                "target": t.model_dump(),
                "profile": "Test",
                "recording_session": group,
                "features": [{"harmonics": np.eye(6)[i].tolist()}],
            }
            (tmp_path / f"{group}-{i}.json").write_text(json.dumps(row))
    takes = load_takes(tmp_path, profile)
    assert len(takes) == 4
    regions = ["yellow", "white"]
    assert classify(takes, 440, regions, np.eye(6)[0])[0] == "yellow"
    assert classify(takes, 440, regions, np.ones(6)) is None
    assert (
        classify(
            [row for row in takes if row[2] == "first"], 440, regions, np.eye(6)[0]
        )
        is None
    )
