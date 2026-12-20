"""Condition-level EEG channel assessment using PyPREP."""

import numpy as np

RANDOM_SEED = 435656
FLAT_THRESHOLD_V = 1e-15
DEVIATION_Z_THRESHOLD = 5.0
CORRELATION_WINDOW_SEC = 1.0
CORRELATION_THRESHOLD = 0.40
CORRELATION_BAD_FRACTION = 0.01
RANSAC_N_SAMPLES = 50
RANSAC_SAMPLE_PROPORTION = 0.25
RANSAC_CORRELATION_THRESHOLD = 0.75
RANSAC_BAD_FRACTION = 0.40
RANSAC_WINDOW_SEC = 5.0


def check_condition_signal(raw):
    """Check whether any channels survive the 1 Hz detrended signal precheck."""
    from pyprep.removeTrend import removeTrend

    data = raw.get_data()
    detrended = removeTrend(data.copy(), raw.info["sfreq"], matlab_strict=False)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        std = np.nanstd(detrended, axis=1)
        mad = np.nanmedian(
            np.abs(detrended - np.nanmedian(detrended, axis=1, keepdims=True)), axis=1
        )
    nonfinite = ~np.isfinite(data).all(axis=1) | ~np.isfinite(detrended).all(axis=1)
    flat_std = ~np.isfinite(std) | (std < FLAT_THRESHOLD_V)
    flat_mad = ~np.isfinite(mad) | (mad < FLAT_THRESHOLD_V)
    unusable = nonfinite | flat_std | flat_mad
    return {
        "usable_channels": int((~unusable).sum()),
        "nonfinite_channels": [ch for ch, flag in zip(raw.ch_names, nonfinite) if flag],
        "flat_channels": [ch for ch, flag in zip(raw.ch_names, flat_std | flat_mad) if flag],
    }


def channel_decisions(channel_names, evidence):
    """Count independent evidence families, with NaN/flatness as a hard failure."""
    def flagged(reason):
        return np.isin(channel_names, evidence.get(reason, []))

    hard = flagged("bad_by_nan") | flagged("bad_by_flat")
    amplitude = flagged("bad_by_deviation")
    correlation = flagged("bad_by_correlation") | flagged("bad_by_dropout")
    ransac = flagged("bad_by_ransac")
    failures = hard.astype(int) + amplitude.astype(int) + correlation.astype(int) + ransac.astype(int)
    bad = hard | (failures >= 2)
    return [
        {"channel": ch, "hard_failure": bool(hard[i]), "amplitude": bool(amplitude[i]),
         "correlation_or_dropout": bool(correlation[i]), "ransac": bool(ransac[i]),
         "failed_families": int(failures[i]), "final_bad": bool(bad[i])}
        for i, ch in enumerate(channel_names)
    ]


def detect_bad_channels(raw):
    """Run the four-family PyPREP detector on one extracted condition."""
    from pyprep.find_noisy_channels import NoisyChannels

    result = {"status": "DETECTOR_ERROR", "reason": "", "bad_channels": [], "decisions": []}
    try:
        precheck = check_condition_signal(raw)
        result.update(precheck)
        if precheck["usable_channels"] == 0:
            return dict(result, status="GLOBAL_QC_FAIL", reason="all_channels_unusable_after_detrending")
        detector = NoisyChannels(raw.copy(), do_detrend=True, random_state=RANDOM_SEED,
                                 matlab_strict=False, ransac=True, correlation=True,
                                 reject_by_annotation=None)
        detector.find_bad_by_nan_flat(flat_threshold=FLAT_THRESHOLD_V)
        detector.find_bad_by_deviation(deviation_threshold=DEVIATION_Z_THRESHOLD)
        detector.find_bad_by_correlation(correlation_secs=CORRELATION_WINDOW_SEC,
                                         correlation_threshold=CORRELATION_THRESHOLD,
                                         frac_bad=CORRELATION_BAD_FRACTION)
    except Exception as exc:
        return dict(result, reason=f"{type(exc).__name__}: {exc}")
    try:
        detector.find_bad_by_ransac(n_samples=RANSAC_N_SAMPLES, sample_prop=RANSAC_SAMPLE_PROPORTION,
                                    corr_thresh=RANSAC_CORRELATION_THRESHOLD, frac_bad=RANSAC_BAD_FRACTION,
                                    corr_window_secs=RANSAC_WINDOW_SEC, channel_wise=False)
    except Exception as exc:
        message = str(exc)
        if "Too many noisy channels in the data to reliably perform RANSAC" in message:
            return dict(result, status="CONDITION_QC_FAIL", reason="too_many_noisy_channels_before_ransac")
        if "Too few channels in the original data to reliably perform RANSAC" in message:
            return dict(result, status="CONDITION_QC_FAIL", reason="insufficient_usable_channels_for_ransac")
        return dict(result, reason=f"{type(exc).__name__}: {exc}")
    decisions = channel_decisions(raw.ch_names, detector.get_bads(as_dict=True))
    bads = [row["channel"] for row in decisions if row["final_bad"]]
    return dict(result, status="SUCCESS", decisions=decisions, bad_channels=bads)
