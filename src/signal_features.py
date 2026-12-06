"""Single-window features for the PPG-DaLiA wrist-reading reliability project.

Each synchronized window covers 8 seconds: 512 wrist PPG samples at 64 Hz,
256 three-axis wrist ACC samples at 32 Hz. The synchronized subject archives store wrist acceleration in g.
Raw E4 ACC.csv exports use units of 1/64 g. No chest signal, participant ID, activity ID, or reference heart
rate is used here. PPG HR denotes the *estimate being checked*.

The spectra use a Hann window and a shared zero-padded frequency grid. The
independent Fourier spacing for 8 s of data is 7.5 bpm; the finer grid just
locates spectral peaks more conveniently.
"""
import numpy as np

PPG_FS = 64
ACC_FS = 32
WINDOW_SECONDS = 8
MIN_HR_BPM = 40.0
MAX_HR_BPM = 210.0
FUZZY_WARN_AT = 0.5

PPG_FEATURE_NAMES = (
    "ppg_hr_bpm",
    "ppg_peak_fraction",
    "ppg_runner_up_ratio",
    "ppg_band_fraction",
    "ppg_spectral_entropy",
    "ppg_periodicity",
    "ppg_step_rms",
    "ppg_largest_step",
    "ppg_flat_fraction",
    "ppg_half_amplitude_ratio",
)
MOTION_FEATURE_NAMES = (
    "acc_dynamic_rms_g",
    "acc_peak_bpm",
    "acc_peak_fraction",
    "motion_overlap",
)
# The signal has the same physical grid after zero padding at both input rates.
_GRID_BPM = np.fft.rfftfreq(PPG_FS * WINDOW_SECONDS * 8, d=1 / PPG_FS) * 60
_PULSE_BINS = (_GRID_BPM >= MIN_HR_BPM) & (_GRID_BPM <= MAX_HR_BPM)
# Start at 20 cycles/min to admit a second harmonic inside the pulse range.
_MOTION_BINS = (_GRID_BPM >= MIN_HR_BPM / 2) & (_GRID_BPM <= MAX_HR_BPM)
_PPG_HANN = np.hanning(PPG_FS * WINDOW_SECONDS)
_ACC_HANN = np.hanning(ACC_FS * WINDOW_SECONDS)


def _spectrum(centered, fs, taper):
    """One spectrum per column; use the common frequency range of both devices."""
    tapered = centered * taper[:, None] if centered.ndim == 2 else centered * taper
    spectrum = np.fft.rfft(tapered, n=fs * WINDOW_SECONDS * 8, axis=0)
    return np.abs(spectrum) ** 2


def _ppg_features(ppg):
    centered = ppg - ppg.mean()
    rms = np.sqrt(np.mean(centered ** 2))
    if rms <= np.finfo(float).eps:
        raise ValueError("PPG window is flat; no spectral heart rate can be estimated.")
    scaled = centered / rms
    power = _spectrum(scaled, PPG_FS, _PPG_HANN)
    pulse_power = power[_PULSE_BINS]
    bpm = _GRID_BPM[_PULSE_BINS]
    total = pulse_power.sum()
    if total <= np.finfo(float).eps:
        raise ValueError("PPG window contains no measurable pulse-band power.")
    peak_idx = int(np.argmax(pulse_power))
    peak = float(bpm[peak_idx])
    # Integrate one original Fourier bin on each side. Exclude the wider main
    # lobe of the Hann window before looking for a competing peak.
    peak_region = np.abs(bpm - peak) <= 7.5
    other_region = np.abs(bpm - peak) >= 15.0
    peak_fraction = pulse_power[peak_region].sum() / total
    runner_up = pulse_power[other_region].max() / pulse_power[peak_idx]
    distribution = pulse_power / total
    nonzero = distribution[distribution > 0]
    entropy = -np.sum(nonzero * np.log(nonzero)) / np.log(len(distribution))

    lag = round(60 * PPG_FS / peak)
    first, second = scaled[:-lag], scaled[lag:]
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    periodicity = float(np.dot(first, second) / denominator) if denominator > 0 else 0.
    half_amplitude = scaled.reshape(2, -1).std(axis=1)
    amplitude_ratio = float(half_amplitude.min() / max(half_amplitude.max(), 1e-12))
    steps = np.diff(scaled)
    return {
        "ppg_hr_bpm": peak,
        "ppg_peak_fraction": float(peak_fraction),
        "ppg_runner_up_ratio": float(runner_up),
        "ppg_band_fraction": float(total / power[1:].sum()),
        "ppg_spectral_entropy": float(entropy),
        "ppg_periodicity": float(np.clip(periodicity, -1, 1)),
        "ppg_step_rms": float(np.sqrt(np.mean(steps ** 2))),
        "ppg_largest_step": float(np.max(np.abs(steps))),
        "ppg_flat_fraction": float(np.mean(np.abs(steps) < 1e-8)),
        "ppg_half_amplitude_ratio": amplitude_ratio,
    }


def _motion_features(acc_g, pulse_bpm):
    # Remove the static acceleration on each axis, retaining changes from
    # movement and wrist rotation. Sum power across axes to avoid sign cancellation.
    dynamic = acc_g - acc_g.mean(axis=0)
    rms_g = float(np.sqrt(np.mean(np.sum(dynamic ** 2, axis=1))))
    axis_power = _spectrum(dynamic, ACC_FS, _ACC_HANN)
    grid = _GRID_BPM[:len(axis_power)]
    bins = _MOTION_BINS[:len(axis_power)]
    power = np.sum(axis_power, axis=1)[bins]
    bpm = grid[bins]
    total = float(power.sum())
    if total <= np.finfo(float).eps:
        return dict(acc_dynamic_rms_g=rms_g, acc_peak_bpm=0.0, acc_peak_fraction=0.0,
                    motion_overlap=0.0)
    peak = float(bpm[np.argmax(power)])
    peak_fraction = float(power[np.abs(bpm - peak) <= 7.5].sum() / total)
    # Soft proximity to the dominant motion rate or its second harmonic.
    # Similar rates alone cannot establish that wrist motion caused an HR error.
    distance = min(abs(pulse_bpm - peak), abs(pulse_bpm - 2 * peak))
    proximity = float(np.clip(1 - distance / 15.0, 0, 1))
    # Diffuse, non-periodic motion should contribute little frequency evidence.
    concentration = float(np.clip(peak_fraction / 0.60, 0, 1))
    return dict(acc_dynamic_rms_g=rms_g, acc_peak_bpm=peak, acc_peak_fraction=peak_fraction,
                motion_overlap=proximity * concentration)


def window_features(ppg, acc, *, acc_unit="g"):
    """Compute finite numerical features from a synchronized 8-second window.

    ppg: (512,) or (512, 1). acc: (256, 3). Default 'g' matches the bundled
    NPZ and official synchronized PKL. Use 'device' only for raw E4 counts. A flat PPG,
    non-finite input, or invalid shape raises ValueError. Static ACC is valid.
    """
    ppg = np.asarray(ppg, dtype=float)
    if ppg.shape == (PPG_FS * WINDOW_SECONDS, 1):
        ppg = ppg[:, 0]
    acc = np.asarray(acc, dtype=float)
    if ppg.shape != (PPG_FS * WINDOW_SECONDS,) or acc.shape != (ACC_FS * WINDOW_SECONDS, 3):
        raise ValueError("Expected 512 PPG samples and 256 × 3 ACC samples for exactly 8 s.")
    if not np.isfinite(ppg).all() or not np.isfinite(acc).all():
        raise ValueError("Non-finite wrist samples in input window.")
    if acc_unit not in {"device", "g"}:
        raise ValueError("acc_unit must be 'device' (1/64 g) or 'g'.")
    features = _ppg_features(ppg)
    acc_g = acc / 64 if acc_unit == "device" else acc
    features.update(_motion_features(acc_g, features["ppg_hr_bpm"]))
    return features


def motion_fuzzy_risk(acc_dynamic_rms_g, motion_overlap):
    """Score substantial wrist movement AND overlap between motion and PPG rhythms."""
    if not np.isfinite(acc_dynamic_rms_g) or not np.isfinite(motion_overlap):
        raise ValueError("Fuzzy inputs must be finite.")
    if not 0 <= motion_overlap <= 1 or acc_dynamic_rms_g < 0:
        raise ValueError("Expected overlap in [0,1] and non-negative RMS.")
    substantial = float(np.clip((acc_dynamic_rms_g - 0.04) / (0.25 - 0.04), 0, 1))
    return float(min(substantial, motion_overlap))


def wrist_risks(nn_reliability, acc_dynamic_rms_g, motion_overlap):
    """Return the motion-rule score and its fuzzy OR with low NN reliability."""
    if not np.isfinite(nn_reliability):
        raise ValueError("Fuzzy inputs must be finite.")
    if not 0 <= nn_reliability <= 1:
        raise ValueError("Expected reliability in [0,1].")
    movement_risk = motion_fuzzy_risk(acc_dynamic_rms_g, motion_overlap)
    return movement_risk, float(max(1 - nn_reliability, movement_risk))


def fuzzy_risk(nn_reliability, acc_dynamic_rms_g, motion_overlap):
    """Return the combined risk used for the wrist-reading warning."""
    return wrist_risks(nn_reliability, acc_dynamic_rms_g, motion_overlap)[1]
