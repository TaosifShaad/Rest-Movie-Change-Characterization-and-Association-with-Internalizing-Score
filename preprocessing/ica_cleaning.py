"""Condition-specific Extended Infomax and ICLabel cleaning."""

import mne
import numpy as np

RANDOM_SEED = 435656
ICA_HIGH_PASS_HZ = 1.0
MAX_ADAPTIVE_REFITS = 2
MAX_COMBINED_REFITS = 2
CHANNEL_NOISE_PROBABILITY = 0.80
CHANNEL_NOISE_COUNT = 5
BROAD_DOMINANCE_FRACTION = 0.80
BROAD_DOMINANCE_RATIO = 3.0
ICLABEL_CLASSES = ["brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other"]
ARTIFACT_THRESHOLDS = {"eye blink": 0.80, "muscle artifact": 0.80, "channel noise": 0.80,
                       "line noise": 0.80, "heart beat": 0.90}


def prepare_ica_signal(raw, bad_channels):
    """Reference measured electrodes and high-pass only the ICA fitting copy."""
    working = raw.copy().load_data()
    working.info["bads"] = list(bad_channels)
    working.set_eeg_reference("average", projection=False, verbose="ERROR")
    working.filter(ICA_HIGH_PASS_HZ, None, picks="eeg",
                   skip_by_annotation=("edge", "bad_acq_skip"), verbose="ERROR")
    return working


def fit_ica_and_label(ica_raw):
    from mne_icalabel.iclabel import iclabel_label_components

    picks = mne.pick_types(ica_raw.info, eeg=True, exclude="bads")
    n_components = len(picks) - 1
    if n_components < 2:
        raise ValueError("Too few usable EEG electrodes for ICA")
    ica = mne.preprocessing.ICA(n_components=n_components, method="infomax",
                                fit_params={"extended": True}, max_iter="auto", random_state=RANDOM_SEED)
    ica.fit(ica_raw, picks=picks, reject_by_annotation=True, verbose="ERROR")
    probabilities = iclabel_label_components(ica_raw, ica, inplace=True, backend="onnx")
    if probabilities.shape != (ica.n_components_, len(ICLABEL_CLASSES)) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid ICLabel probability matrix")
    return ica, probabilities


def detect_channel_noise_dominance(ica, probabilities):
    dominant = np.asarray(ica.ch_names)[np.argmax(np.abs(ica.get_components()), axis=0)]
    noise_index = ICLABEL_CLASSES.index("channel noise")
    strong = (np.argmax(probabilities, axis=1) == noise_index) & (probabilities[:, noise_index] >= CHANNEL_NOISE_PROBABILITY)
    names, counts = np.unique(dominant[strong], return_counts=True)
    return names[counts >= CHANNEL_NOISE_COUNT].tolist()


def detect_broad_dominance(ica):
    components = np.abs(ica.get_components())
    if components.ndim != 2 or components.shape[0] < 2 or components.shape[1] < 1:
        raise ValueError("Invalid ICA component matrix")
    dominant = np.asarray(ica.ch_names)[np.argmax(components, axis=0)]
    names, counts = np.unique(dominant, return_counts=True)
    top = int(np.argmax(counts))
    channel = names[top]
    fraction = counts[top] / components.shape[1]
    maps = components[:, dominant == channel]
    largest = maps.max(axis=0)
    second = np.partition(maps, -2, axis=0)[-2]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = largest / second
    finite = ratios[np.isfinite(ratios)]
    median_ratio = float(np.median(finite)) if len(finite) else np.inf
    return [str(channel)] if fraction >= BROAD_DOMINANCE_FRACTION and median_ratio >= BROAD_DOMINANCE_RATIO else []


def artifact_components(probabilities):
    mask = np.zeros(len(probabilities), dtype=bool)
    for label, threshold in ARTIFACT_THRESHOLDS.items():
        mask |= probabilities[:, ICLABEL_CLASSES.index(label)] >= threshold
    return np.flatnonzero(mask).tolist()


def interpolate_channels(raw, targets, donor_restrictions=()):
    """Reconstruct target electrodes with spherical splines, excluding restricted donors."""
    targets = list(dict.fromkeys(targets))
    donor_restrictions = list(dict.fromkeys(donor_restrictions))
    if not set(targets + donor_restrictions).issubset(raw.ch_names):
        raise ValueError("Unknown interpolation channel")
    if set(targets) & set(donor_restrictions):
        raise ValueError("Interpolation targets and excluded donors must be distinct")
    if targets:
        raw.info["bads"] = targets
        raw.interpolate_bads(reset_bads=True, mode="accurate", method={"eeg": "spline"},
                             exclude=donor_restrictions, on_bad_position="raise", verbose="ERROR")
        raw.info["bads"] = []
    return raw


def clean_with_ica(raw, initial_bad_channels):
    """Fit initial adaptive ICA, then refine it with both electrode safeguards."""
    if not set(initial_bad_channels).issubset(raw.ch_names):
        raise ValueError("Unknown initial bad channel")
    bads = list(dict.fromkeys(initial_bad_channels))
    if not np.isfinite(raw.get_data(picks=[ch for ch in raw.ch_names if ch not in bads])).all():
        raise ValueError("Non-finite values remain in usable EEG channels")
    ica, probabilities = fit_ica_and_label(prepare_ica_signal(raw, bads))
    refits = []
    for stage, limit in (("channel_noise", MAX_ADAPTIVE_REFITS), ("combined", MAX_COMBINED_REFITS)):
        for _ in range(limit):
            triggers = detect_channel_noise_dominance(ica, probabilities)
            if stage == "combined":
                triggers += detect_broad_dominance(ica)
            new_bads = [ch for ch in raw.ch_names if ch in triggers and ch not in bads]
            if not new_bads:
                break
            bads.extend(new_bads)
            refits.append({"stage": stage, "added_channels": new_bads})
            ica, probabilities = fit_ica_and_label(prepare_ica_signal(raw, bads))
    remaining = sorted(set(detect_channel_noise_dominance(ica, probabilities) + detect_broad_dominance(ica)))
    excluded = artifact_components(probabilities)
    cleaned = raw.copy().load_data()
    cleaned.info["bads"] = bads
    cleaned.set_eeg_reference("average", projection=False, verbose="ERROR")
    if list(ica.ch_names) != [ch for ch in cleaned.ch_names if ch not in bads]:
        raise ValueError("ICA electrodes do not match the original usable electrodes")
    ica.apply(cleaned, exclude=excluded, verbose="ERROR")
    interpolate_channels(cleaned, bads)
    cleaned.set_eeg_reference("average", projection=False, verbose="ERROR")
    summary = {"status": "ICA_REVIEW_REQUIRED" if remaining else "SUCCESS",
               "initial_bad_channels": list(initial_bad_channels), "final_bad_channels": bads,
               "refits": refits, "unresolved_channels": remaining, "n_components": int(ica.n_components_),
               "ica_iterations": int(ica.n_iter_), "excluded_components": excluded,
               "iclabel_probabilities": probabilities.tolist()}
    return cleaned, summary
