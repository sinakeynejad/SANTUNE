"""Per-instrument nearest-centroid matching with held-out session checks."""

import json

import numpy as np

from .models import cents


def load_takes(folder, profile):
    result = []
    for path in folder.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("profile") != profile.name:
                continue
            target = next(
                (t for t in profile.targets if t.model_dump() == data.get("target")),
                None,
            )
            if target is None:
                continue
            rows = [row["harmonics"] for row in data["features"]]
            if rows and np.shape(rows) == (len(rows), 6):
                result.append(
                    (
                        target.hz,
                        target.region,
                        data["recording_session"],
                        np.median(rows, axis=0),
                    )
                )
        except (ValueError, OSError, TypeError, KeyError):
            continue
    return result


def classify(takes, hz, regions, harmonics):
    rows = [
        (r, g, x) for f, r, g, x in takes if abs(cents(hz, f)) <= 35 and r in regions
    ]
    groups = {g for _, g, _ in rows}
    if len(groups) < 2:
        return None

    def distances(training, query):
        return sorted(
            (
                float(
                    np.linalg.norm(
                        query
                        - np.mean([x for r, _, x in training if r == region], axis=0)
                    )
                ),
                region,
            )
            for region in regions
        )

    errors = []
    for group in groups:
        training = [row for row in rows if row[1] != group]
        held = [row for row in rows if row[1] == group]
        if any(not any(r == region for r, _, _ in training) for region in regions):
            return None
        for region, _, x in held:
            best, second, *_ = distances(training, x)
            if best[1] != region or best[0] >= 0.8 * second[0]:
                return None
            errors.append(best[0])
    best, second, *_ = distances(rows, harmonics)
    if best[0] > max(0.05, 2 * max(errors)) or best[0] >= 0.8 * second[0]:
        return None
    return best[1], 1 - best[0] / second[0]
