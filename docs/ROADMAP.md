# Implementation roadmap
1. Establish Python packaging, CI and reproducible setup.
2. Implement sample-clock audio analysis, profiles and event timing.
3. Connect desktop capture, replay, calibration and export.
4. Validate with synthetic signals and separate physical recording sessions.

Engine milestone: 14 synthetic and file-based checks passed on Windows.

Desktop milestone: dashboard, staff, replay, settings, recording, calibration and export implemented. Sixteen tests passed locally. Benchmark measurements and recording protocol are in README.md.

Next milestone: evaluate annotated independent Santur recordings, measure live latency and GUI timing, compare alternative estimators, and tune region rejection thresholds.
