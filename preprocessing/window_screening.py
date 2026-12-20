"""Recording-adaptive screening of task-aligned four-second EEG windows."""

import mne
import numpy as np

MIN_CALIBRATION_EPOCHS = 20
CV_FOLDS = 5
RANDOM_SEED = 1616
N_INTERPOLATE = [1, 4, 8]
CONSENSUS = [0.05, 0.10, 0.20, 0.30]


def measured_epochs(raw, windows, interpolated_channels):
    """Read independent measured electrodes without altering the source EEG."""
    if not np.isclose(raw.info["sfreq"], 100):
        raise ValueError("Screening thresholds require 100 Hz EEG")
    if not set(interpolated_channels).issubset(raw.ch_names):
        raise ValueError("Unknown historical interpolation channel")
    measured = [ch for ch in raw.ch_names if ch not in interpolated_channels]
    if len(measured) < 5:
        raise ValueError("Insufficient measured electrodes for spatial screening")
    picks = [raw.ch_names.index(ch) for ch in measured]
    data = raw.get_data(picks=picks)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite screening EEG")
    referenced = data * 1e6
    referenced -= np.median(referenced, axis=0, keepdims=True)
    bounds = [(row["start_sample_inclusive"], row["stop_sample_exclusive"]) for row in windows]
    if any(not (0 <= start < stop <= raw.n_times and stop - start == 400) for start, stop in bounds):
        raise ValueError("Screening requires complete 400-sample windows")
    epochs = np.stack([data[:, start:stop] for start, stop in bounds])
    diagnostic = np.stack([referenced[:, start:stop] for start, stop in bounds])
    info = mne.pick_info(raw.info, picks, copy=True)
    info["bads"] = []
    return epochs, diagnostic, info


def sustained_step(epoch):
    """Maximum same-direction level shift across two consecutive 250 ms segments."""
    candidates = []
    for change_point in range(50, epoch.shape[1] - 50 + 1, 10):
        pre = np.median(epoch[:, change_point - 50:change_point], axis=1)
        post1 = np.median(epoch[:, change_point:change_point + 25], axis=1)
        post2 = np.median(epoch[:, change_point + 25:change_point + 50], axis=1)
        shift1, shift2 = post1 - pre, post2 - pre
        sustained = np.where(np.sign(shift1) == np.sign(shift2),
                             np.minimum(np.abs(shift1), np.abs(shift2)), 0.0)
        candidates.append((change_point, sustained))
    if not candidates:
        raise ValueError("No sustained-step candidate")
    point, per_channel = max(candidates, key=lambda value: float(np.max(value[1])))
    channel = int(np.argmax(per_channel))
    return float(per_channel[channel]), channel, point


def screen_morphology(diagnostic_epochs, bad_overlap):
    """Evaluate four artifact families and two independent extreme-activity safeguards."""
    diagnostic_epochs = np.asarray(diagnostic_epochs)
    if diagnostic_epochs.ndim != 3 or diagnostic_epochs.shape[-1] != 400 or len(diagnostic_epochs) != len(bad_overlap):
        raise ValueError("Morphology requires matched 400-sample window arrays")
    if not np.isfinite(diagnostic_epochs).all() or not np.isfinite(bad_overlap).all() or np.any(np.asarray(bad_overlap) < 0):
        raise ValueError("Invalid morphology signal or BAD overlap")
    rows = []
    for epoch, bad_sec in zip(diagnostic_epochs, bad_overlap):
        absolute = np.abs(epoch)
        ptp = np.ptp(epoch, axis=1)
        jump = np.max(np.abs(np.diff(epoch, axis=1)), axis=1)
        amplitude = bool(np.max(ptp) > 400.0)
        spatial = bool(np.mean(np.sum(absolute > 200.0, axis=0) >= 8) >= 0.10
                       or np.max(np.sum(absolute > 1000.0, axis=0)) >= 8
                       or np.sum(ptp > 400.0) >= 8)
        abrupt = bool(np.max(jump) > 1000.0 or np.sum(jump > 100.0) >= 8)
        persistent = bool(np.max(100.0 * np.mean(absolute > 1000.0, axis=1)) >= 5.0)
        extreme = bool(np.max(absolute) > 1000.0)
        step, _, _ = sustained_step(epoch)
        rejected = bad_sec > 0 or sum((amplitude, spatial, abrupt, persistent)) >= 2 or extreme or step > 200.0
        rows.append({"morphology_decision": "REJECT" if rejected else "RETAIN",
                     "amplitude_family": amplitude, "spatial_family": spatial,
                     "jump_family": abrupt, "persistent_family": persistent,
                     "extreme_absolute_safeguard": extreme, "max_sustained_step_uV": step,
                     "max_peak_to_peak_uV": float(np.max(ptp)), "max_absolute_uV": float(np.max(absolute)),
                     "max_adjacent_jump_uV": float(np.max(jump))})
    return rows


def spatial_temporal_confirmation(epoch, nearest):
    residual_ptp = []
    quarter_changes = []
    recurrent_counts = []
    for channel, neighbors in enumerate(nearest):
        residual_ptp.append(float(np.ptp(epoch[channel] - np.median(epoch[neighbors], axis=0))))
        levels = np.array([np.median(epoch[channel, offset:offset + 25]) for offset in range(0, 400, 25)])
        changes = np.abs(np.diff(levels))
        quarter_changes.append(float(np.max(changes)))
        recurrent_counts.append(int(np.sum(changes > 100.0)))
    spatial = max(residual_ptp)
    temporal = max(quarter_changes)
    recurrent = max(recurrent_counts)
    return spatial, temporal, recurrent


def screen_autoreject(epochs_volts, diagnostic_epochs, info, bad_overlap):
    """Calibrate global and local rejection rules using the recording's zero-BAD epochs."""
    epochs_volts = np.asarray(epochs_volts)
    diagnostic_epochs = np.asarray(diagnostic_epochs)
    if epochs_volts.ndim != 3 or epochs_volts.shape[-1] != 400 or epochs_volts.shape != diagnostic_epochs.shape or len(epochs_volts) != len(bad_overlap):
        raise ValueError("AutoReject requires matched 400-sample window arrays")
    if not np.isfinite(epochs_volts).all() or not np.isfinite(diagnostic_epochs).all() or not np.isfinite(bad_overlap).all() or np.any(np.asarray(bad_overlap) < 0):
        raise ValueError("Invalid AutoReject signal or BAD overlap")
    fit_indices = np.flatnonzero(np.asarray(bad_overlap) == 0.0)
    if len(fit_indices) < MIN_CALIBRATION_EPOCHS:
        return [{"autoreject_decision": "INSUFFICIENT_EVIDENCE", "calibration_epochs": len(fit_indices)}
                for _ in epochs_volts]
    from autoreject import AutoReject, get_rejection_threshold

    epochs = mne.EpochsArray(epochs_volts, info, tmin=0.0, baseline=None, verbose="ERROR")
    fit_epochs = epochs[fit_indices]
    global_threshold = get_rejection_threshold(fit_epochs, random_state=RANDOM_SEED,
                                               ch_types="eeg", cv=CV_FOLDS, verbose=False)["eeg"]
    if not np.isfinite(global_threshold) or global_threshold <= 0:
        raise ValueError("Invalid recording-adaptive global rejection threshold")
    autoreject = AutoReject(n_interpolate=np.asarray(N_INTERPOLATE), consensus=np.asarray(CONSENSUS),
                            cv=CV_FOLDS, picks="eeg", thresh_method="bayesian_optimization",
                            n_jobs=1, random_state=RANDOM_SEED, verbose=False)
    autoreject.fit(fit_epochs)
    log = autoreject.get_reject_log(epochs)
    if log.labels.shape != epochs_volts.shape[:2] or not np.isfinite(log.labels).all() or len(log.bad_epochs) != len(epochs):
        raise ValueError("Missing AutoReject decision evidence")
    global_flags = np.max(np.ptp(epochs_volts, axis=2), axis=1) > global_threshold
    positions = np.array([ch["loc"][:3] for ch in info["chs"]])
    if len(positions) < 5 or not np.isfinite(positions).all() or np.any(np.linalg.norm(positions, axis=1) == 0):
        raise ValueError("Invalid measured electrode positions")
    nearest = [[int(j) for j in np.argsort(np.linalg.norm(positions - pos, axis=1)) if j != i][:4]
               for i, pos in enumerate(positions)]
    rows = []
    for index, (epoch, bad_sec) in enumerate(zip(diagnostic_epochs, bad_overlap)):
        local_channels = np.flatnonzero(log.labels[index] > 0)
        spatial, temporal, recurrent = spatial_temporal_confirmation(epoch, nearest)
        confirmed = spatial > 300.0 or (temporal > 100.0 and recurrent >= 2)
        rejected = bool(bad_sec > 0 or global_flags[index] or log.bad_epochs[index]
                        or (len(local_channels) > 0 and confirmed))
        rows.append({"autoreject_decision": "REJECT" if rejected else "RETAIN",
                     "calibration_epochs": len(fit_indices), "global_autoreject_threshold_uV": float(global_threshold) * 1e6,
                     "global_autoreject_flag": bool(global_flags[index] or bad_sec > 0),
                     "local_autoreject_bad_epoch": bool(log.bad_epochs[index] or bad_sec > 0),
                     "flagged_channels": ";".join(info.ch_names[i] for i in local_channels),
                     "max_spatial_residual_ptp_uV": spatial, "max_temporal_change_uV": temporal,
                     "max_recurrent_changes": recurrent, "spatial_confirmation": spatial > 300.0,
                     "temporal_confirmation": temporal > 100.0 and recurrent >= 2,
                     "local_consensus": float(autoreject.consensus_["eeg"]),
                     "local_n_interpolate": int(autoreject.n_interpolate_["eeg"])})
    return rows


def apply_consensus(morphology, autoreject, bad_overlap=0.0):
    """Retain only dual-retain windows with complete evidence and no BAD overlap."""
    try:
        bad_overlap = float(bad_overlap)
    except (TypeError, ValueError):
        return "EXCLUDE", "INSUFFICIENT_SCREENING_EVIDENCE"
    if not np.isfinite(bad_overlap) or bad_overlap < 0:
        return "EXCLUDE", "INSUFFICIENT_SCREENING_EVIDENCE"
    if bad_overlap > 0:
        return "EXCLUDE", "POSITIVE_BAD_OVERLAP"
    if morphology not in {"RETAIN", "REJECT"} or autoreject not in {"RETAIN", "REJECT"}:
        return "EXCLUDE", "INSUFFICIENT_SCREENING_EVIDENCE"
    if morphology == autoreject == "RETAIN":
        return "ACCEPT", ""
    if morphology == autoreject == "REJECT":
        return "EXCLUDE", "EXCLUDED_CONSENSUS_REJECT"
    return "EXCLUDE", "EXCLUDED_DETECTOR_DISAGREEMENT"
