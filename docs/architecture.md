# Engineering decisions
Use one sample-indexed analysis engine for live input and offline replay. A worker consumes bounded microphone buffers so analysis and disk access stay outside PortAudio callbacks. Quantize inter-onset intervals against a user-selected quarter-note tempo. Keep overlapping profile targets ambiguous until instrument-specific calibration can distinguish them.
