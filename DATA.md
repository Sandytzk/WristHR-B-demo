# Data source and target

The project uses **PPG-DaLiA** (Reiss, Indlekofer, and Schmidt, 2019), from the UCI Machine Learning Repository.

[Dataset page](https://archive.ics.uci.edu/dataset/495/ppg+dalia) · [Dataset DOI](https://doi.org/10.24432/C53890) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) · [Original paper](https://doi.org/10.3390/s19143079)

The compact recordings contain synchronized wrist PPG (64 Hz), three-axis acceleration (32 Hz), and published ECG-derived reference heart rate for 15 participants. Acceleration is stored in g; the converter checks the source scale and converts from 1/64 g when needed.

The reference values come from the authors' ECG processing. Raw chest ECG, other physiological channels, activity labels, and demographic information remain in the original release rather than the compact files.

## Windows and fields

Each row in `data/processed/windows.csv` is an eight-second window: 512 PPG samples and 256 three-axis acceleration samples. Starts are two seconds apart, so windows overlap. `start_s=0` marks the beginning of the synchronized recording.

| Field | Meaning |
|---|---|
| `subject`, `start_s` | Participant ID and window start time in seconds; used to find waveforms and assign participant splits |
| `ppg_hr_bpm` | Initial heart-rate estimate from the wrist PPG spectrum |
| `reference_hr_bpm` | Published ECG-derived reference heart rate for the same window |
| Other `ppg_*` fields | PPG peak concentration, competing peak strength, pulse-band energy, spectral entropy, periodicity, sample changes, flatness, and amplitude consistency; together with `ppg_hr_bpm`, these form the ten network inputs |
| `acc_dynamic_rms_g` | RMS magnitude of three-axis acceleration after subtracting each axis's mean |
| `acc_peak_bpm` | Dominant motion rhythm, expressed as cycles per minute |
| `acc_peak_fraction` | Fraction of motion-band power near the dominant motion peak |
| `motion_overlap` | Proximity of the PPG peak to the motion peak or its second harmonic, weighted by motion peak concentration |

`data/subjects/S1.npz` through `S15.npz` store `bvp`, `acc`, `hr_ref`, `start_s`, the participant ID, sampling rates, and acceleration unit. Use the participant and start time to recover the waveforms behind any feature-table row. `data/preview_S1.csv` shows the first eight seconds of S1 for inspection in a spreadsheet; acceleration appears on alternate rows because its sampling rate is half the PPG rate.

## Learning target and motion rules

The target is whether the wrist estimate lies within a chosen error tolerance:

```text
accurate = abs(ppg_hr_bpm - reference_hr_bpm) <= 10 bpm
```

Accurate windows receive label 1; larger errors receive label 0. The 10 bpm tolerance is a project setting controlled by `--tolerance-bpm`. PPG-DaLiA supplies continuous reference heart rates, and this project derives the binary labels. Labels describe measurement error, not its cause.

The network uses only the ten PPG features. Acceleration feeds the separate fuzzy rules, and ECG reference values are used for labels and evaluation.

The PPG estimate is the largest spectral peak between 40 and 210 bpm after applying a Hann window. Zero padding gives a finer grid for locating peaks; the original Fourier spacing of an eight-second recording is 7.5 bpm. `src/signal_features.py` defines the features and the fixed fuzzy-rule settings.

## Provenance and reconstruction

| File | Record |
|---|---|
| `data/source_release.json` | Official URLs, dataset attribution, license, archive sizes, SHA-256 hashes, and synchronization details |
| `data/source_manifest.json` | Source units, alignment counts, and SHA-256 hashes of the compact participant files |
| `data/processed/windows.audit.json` | Input lengths, reference-window counts, retained windows, and exclusion reasons for each participant |
| `data/PPG-DaLiA_official_readme.pdf` | The authors' data guide |

The packaged table contains 64,697 windows. The participant split keeps all overlapping windows from a person together within each fold.

From the project root, verify the existing compact recordings:

```bash
./WristHR_B/bin/python fetch_data.py
```

When all recordings match the local manifest, this checks their hashes and exits. If they are missing or fail verification, the command downloads the official archive and rebuilds them. Reconstruction requires about 6 GB of free cache space. An existing official outer ZIP, inner `data.zip`, or extracted `PPG_FieldStudy` folder can be supplied with `--archive`; see `fetch_data.py --help` for options.

Rebuild the feature table into a separate location:

```bash
./WristHR_B/bin/python prepare_windows.py --output rebuilt/windows.csv
```

This also creates `rebuilt/windows.audit.json`. Normal training reads the prepared table directly.

## Attribution

The data are released under CC BY 4.0. Retain attribution and the license link, cite the dataset and paper, and identify the transformations: channel selection, acceleration-unit conversion where needed, NumPy export, and feature extraction. The derived data retain the source attribution and license.

Reiss, A., Indlekofer, I., Schmidt, P., and Van Laerhoven, K. (2019). *Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks*. Sensors, 19(14), 3079. [https://doi.org/10.3390/s19143079](https://doi.org/10.3390/s19143079)
