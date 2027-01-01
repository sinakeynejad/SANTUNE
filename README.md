# Santune
Intelligent Santur Audio Analysis

Santune is an offline Windows desktop application that transcribes individual Santur strikes from a microphone or WAV file. It displays Western and Persian note names, octave, measured frequency, target frequency and cents deviation. Profiles can specify exact pitches for Koron, Sori and user-defined tunings.

## Install and launch
Open PowerShell in this clone with Python 3.12 and uv installed.

```powershell
uv sync --locked
uv run python -m santune
```

## Transcribe a session
1. Select the laptop or USB microphone. If Windows denies input, enable microphone access for desktop apps in Windows Settings.
2. Open Settings and set the quarter-note BPM, input rate and block size. The defaults are 120 BPM, 48 kHz and 512 samples. Settings persist when a session starts.
3. Load a profile or use generic chromatic mapping. Select **Save WAV** before **Listen** to keep the raw mono input. Play one note at a time. The waveform, spectrum and level meter reflect the input. Reduce microphone gain if the clipping indicator appears.
4. Each accepted attack adds a provisional row. The next accepted attack supplies the inter-onset interval and finalizes the previous rhythmic value. Stop finalizes the last row with its rhythm unknown. A question mark on the treble staff indicates unknown duration. Double-click any row for all measurements. Pause display freezes the view while analysis continues.
5. Stop and export JSON or CSV. JSON preserves session metadata even with no events. CSV repeats the metadata alongside each event. Export before starting another session or clearing the table. **Replay WAV** processes a local recording through the same engine. Replay supports integer PCM and floating-point WAV at 16–96 kHz and averages stereo channels.

## Instrument profiles
Copy `profiles/custom.json` to a private file and enter measured pitches. The examples in `profiles/illustrative.json` demonstrate the format and deliberately include overlapping regions. Use `profiles/generic.json` for equal-tempered chromatic mapping. The validated schema lives in `src/santune/models.py`.

Each target has a unique ID, Western note spelling, Persian label, octave and frequency in Hz. Optional fields identify the accidental, bridge and region. Region identifiers are `yellow`, `white`, `behind` and `unknown`. Target frequencies are absolute. The reference setting changes A4 in generic mode. Outside the 35-cent matching range the display falls back to generic solfege. Generic mode estimates Mi and Fa koron using Koron cents (default 50). Mi natural and Fa flat share a frequency in equal temperament. Enter separate measured targets for each bridge and octave to capture your actual tuning. Only targets within 35 cents contribute region candidates.

## Calibration and physical evaluation
1. Select a profile with measured, region-labeled targets. Record in a quiet room and keep microphone position and gain fixed within a session.
2. On Calibration, select a target, choose **Record labeled take**, select a private folder and play an isolated strike. Choose **Finish take**. Repeat with soft and loud strikes for low, middle and high targets in all available regions. Each take saves a WAV and a JSON sidecar containing the target, recording-session ID and spectral measurements.
3. Restart the app for a separate recording session and repeat the same targets. Include the same nominal pitch played from different regions. Review the same calibration folder to use its examples during transcription. Matching requires separated training and held-out recording sessions. Unsupported or inconsistent evidence leaves overlapping regions ambiguous.
4. Record repeated strikes and a short original exercise at a known BPM. Save the input WAV and export the corresponding JSON. Record room noise alone and at least one quiet note following a loud ringing note. Note bridge IDs, reference tuning, intended attack times and BPM separately.
5. Reserve an additional session for evaluation. Replay it with the reference profile and compare exported events with the annotations. Count extra and missed attacks, octave errors, region confusion and unclassified events. Compare frequencies in cents and onsets in milliseconds. Those recordings are needed to evaluate beating, resonance, microphone latency and generalization across sessions.

## Architecture
The bounded input callback queues indexed mono blocks. A worker performs analysis and optional WAV writing. The desktop polls snapshots independently. The engine removes frame DC, gates noise, detects energy and spectral-flux transients, runs FFT-accelerated YIN and requires a short run of stable pitch estimates. Profile matching precedes optional region classification. The domain and signal-processing modules have no Qt dependency. See [architecture](docs/architecture.md) and the [roadmap](docs/ROADMAP.md).

## Verification
```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run python scripts/benchmark.py
```

On Windows with Python 3.12.10, the 12-second synthetic benchmark found 24 of 24 repeated attacks and quantized all 23 measured intervals correctly. Across 12 harmonic signals, median absolute pitch error was 0.04 cents and maximum error was 1.21 cents. Maximum onset error was 9.3 ms. Median provisional detection required 85.3 ms of input. Processing took 0.110 seconds wall time and 0.109 seconds CPU. The simulated callback peaked at 0.017 ms across 1,000 calls with immediate draining and no overruns. These figures exclude microphone, driver and GUI latency.

The Santur filter defaults to requiring an early peak followed by decay and stable pitch. This can reject soft or rapidly repeated strikes. Turn it off for sustained tones. Speech with a stable pitch and a similar envelope can still pass.

## Limitations
Pitch tracking assumes one dominant played note. The pitch confidence measures YIN periodicity. Region scores measure tuning proximity or separation between templates. Neither is a calibrated probability. Acoustic duration estimates the active signal envelope and can include sympathetic resonance. Rhythm derives from attack spacing and assumes a quarter-note pulse. Dotted values, ties, rests and meter inference are outside this release. Experimental tempo estimation uses recent intervals and can misread subdivisions. The staff is a rolling pitch and rhythm display. WAV replay currently loads the file into memory. Rhythm and region behavior on a physical Santur require the evaluation above.


The Santur filter checks estimated pitches against Santur min hz (145 Hz by default). Lower this setting for deeper tunings. Explicit low profile targets lower the cutoff automatically. Slow attacks can qualify after 105 ms of stable pitch. Higher voices can still trigger events. JSON analysis_counts lists candidate attacks and frame counts for each detection check. To capture audio for troubleshooting, check Save audio (.wav) before Listen, choose a file, then press Stop to finish it.

### When speech is audible but strings disappear
If the level meter shows near-zero audio during playing, check the input before increasing gain. Turn off microphone audio enhancements and voice noise suppression in Windows or the microphone utility if available. Select the microphone labeled Windows WASAPI and try **WASAPI exclusive** in Settings at 48000 Hz. Close other microphone apps first. Hardware support varies. Disable exclusive mode if opening the stream fails. This mode uses the first input channel. It cannot restore samples already removed by microphone processing.

The Santur filter requires 85 ms of continuous stable tracking below 250 Hz to reject short voiced sounds and pitch glides. This may miss fast low notes. Exported JSON includes the longest near-zero interval in seconds. A quiet room can also trigger this warning.
