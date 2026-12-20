"""HBN EEG preprocessing, recording-quality assessment and analysis export."""

import argparse
import csv
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import mne
import numpy as np

from bad_channel_detection import detect_bad_channels
from ica_cleaning import ICLABEL_CLASSES, clean_with_ica, interpolate_channels
from final_continuous_eeg_segment_epoching_v01 import SegmentAwareEpochSelector, create_windows
from window_screening import apply_consensus, measured_epochs, screen_autoreject, screen_morphology

# HBN defaults. The numerical detector and review rules are validated for this
# channel layout, task design, sampling frequency and four-second window length.
CONFIG = {
    "channels": [f"E{i}" for i in range(1, 129)],
    "reference_channel": "Cz", "montage": "GSN-HydroCel-129", "sfreq": 100.0,
    "rest_task": "RestingState", "movie_task": "ThePresent",
    "event_column": "value", "onset_column": "onset",
    "eyes_open": "instructed_toOpenEyes", "eyes_close": "instructed_toCloseEyes",
    "event_boundary": "boundary", "movie_start": "video_start", "movie_stop": "video_stop",
    "rest_block_min_sec": 19.0, "rest_block_max_sec": 21.0, "rest_blocks": 5,
    "bad_channel_union_limit": 26, "window_seconds": 4.0,
    "minimum_windows": 5, "minimum_duration_sec": 20.0,
}
AVG_REF_TOLERANCE_V = 1e-9
AMPLITUDE_THRESHOLDS_UV = (200, 500, 1000, 5000, 10000)
BAD_DESCRIPTION = "BAD_final_analysis_excluded"
CONDITIONS = ("rest", "movie")
# The review table can include independent diagnostic summaries for compatibility
# with the reviewed input. A difference warrants review of that recording.
REVIEW_QC_FIELDS = ("n_windows", "n_channels_local_ge5pct_1k", "n_channels_local_ge25pct_1k",
                    "pct_any_local_affected_windows", "worst_pct_local_ge1000uV", "max_abs_local_uV")
RECORD_FIELDS = ("subject_id", "release", "condition", "recording_id", "clean_status", "clean_reason",
                 "clean_config", "n_times", "sfreq_hz", "channel_order", "input_signature",
                 "cleaned_fif_path", "initial_bad_channels", "final_bad_channels", "computed_priority",
                 "screen_status", "scientific_disposition", "screened_fif_path", "analysis_eligible")
INTERVAL_FIELDS = ("recording_id", "subject_id", "release", "condition", "start_sample_inclusive",
                   "stop_sample_exclusive", "original_task_start_sec", "original_task_stop_sec",
                   "original_start_sample", "original_stop_sample_exclusive", "rest_eo_block_ordinal")
WINDOW_FIELDS = ("subject_id", "release", "condition", "recording_id", "window_id", "window_ordinal",
                 "start_sample_inclusive", "stop_sample_exclusive", "sfreq_hz", "cleaned_start_sec",
                 "cleaned_stop_sec", "original_task_start_sec", "original_task_stop_sec", "rest_eo_block_ordinal",
                 "movie_temporal_third", "stratum", "processing_pathway", "morphology_decision",
                 "autoreject_decision", "scientific_disposition", "positive_bad_overlap_sec",
                 "final_analysis_action", "acceptance_basis", "exclusion_reason", "participant_paired_eligible",
                 "canonical_fif_path")
PARTICIPANT_FIELDS = ("subject_id", "release", "rest_accepted_window_count", "movie_accepted_window_count",
                      "rest_accepted_duration_seconds", "movie_accepted_duration_seconds", "paired_eligible",
                      "participant_level_exclusion_reason")


def read_table(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows, fields):
    """Publish a complete table so a partial write cannot corrupt stage metadata."""
    path = Path(path)
    other = sorted(set().union(*(row.keys() for row in rows)) - set(fields)) if rows else []
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                     delete=False, prefix=".table_") as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=list(fields) + other)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def names(value):
    return [item.strip() for item in str(value or "").split(";") if item.strip()]


def recording_key(row):
    return (row["subject_id"], row["release"], row["condition"])


def participant_key(row):
    return (row["subject_id"], row["release"])


def load_eeg(path, config=CONFIG):
    raw = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
    try:
        required = config["channels"] + [config["reference_channel"]]
        if not set(required).issubset(raw.ch_names) or not np.isclose(raw.info["sfreq"], config["sfreq"]):
            raise ValueError("BDF channels or sampling frequency differ from configuration")
        return raw
    except Exception:
        raw.close()
        raise


def read_events(path, config):
    import pandas as pd

    events = pd.read_csv(path, sep="\t")
    labels = events[config["event_column"]].astype(str).tolist()
    onsets = events[config["onset_column"]].astype(float).tolist()
    return labels, onsets


def extract_intervals(source, event_intervals, condition, config):
    """Slice the supplied analysis signal using rounded original sample positions."""
    sfreq = float(source.info["sfreq"])
    pieces, intervals = [], []
    cursor = 0
    montage = mne.channels.make_standard_montage(config["montage"])
    for ordinal, (start, stop) in enumerate(event_intervals, 1):
        if not np.isfinite([start, stop]).all():
            raise ValueError("Non-finite task event onset")
        first, last = int(round(start * sfreq)), int(round(stop * sfreq))
        if not 0 <= first < last <= source.n_times:
            raise ValueError(f"Task event interval [{first}, {last}) outside recording")
        if intervals and first < intervals[-1]["original_stop_sample_exclusive"]:
            raise ValueError("Overlapping or out-of-order task intervals")
        data = source.get_data(picks=config["channels"], start=first, stop=last)
        info = mne.create_info(config["channels"], sfreq, ch_types="eeg")
        piece = mne.io.RawArray(data, info, verbose="ERROR")
        piece.set_montage(montage, on_missing="raise", verbose="ERROR")
        pieces.append(piece)
        intervals.append({"start_sample_inclusive": cursor, "stop_sample_exclusive": cursor + last - first,
                          "original_task_start_sec": start, "original_task_stop_sec": stop,
                          "original_start_sample": first, "original_stop_sample_exclusive": last,
                          "rest_eo_block_ordinal": ordinal if condition == "rest" else ""})
        cursor += last - first
    raw = mne.concatenate_raws(pieces, preload=True, verbose="ERROR") if len(pieces) > 1 else pieces[0]
    return raw, intervals


def extract_rest(source, events_path, config=CONFIG):
    labels, onsets = read_events(events_path, config)
    blocks = []
    for index, label in enumerate(labels):
        if label != config["eyes_open"]:
            continue
        for following in range(index + 1, len(labels)):
            next_label = labels[following]
            if next_label == config["eyes_close"]:
                start, stop = onsets[index], onsets[following]
                if config["rest_block_min_sec"] <= stop - start <= config["rest_block_max_sec"]:
                    blocks.append((start, stop))
                break
            if next_label in {config["eyes_open"], config["event_boundary"]}:
                break
    if len(blocks) != config["rest_blocks"]:
        raise ValueError(f"Expected {config['rest_blocks']} valid eyes-open blocks, found {len(blocks)}")
    return extract_intervals(source, blocks, "rest", config)


def extract_movie(source, events_path, config=CONFIG):
    labels, onsets = read_events(events_path, config)
    starts = [time for label, time in zip(labels, onsets) if label == config["movie_start"]]
    stops = [time for label, time in zip(labels, onsets) if label == config["movie_stop"]]
    if len(starts) != 1 or len(stops) != 1 or stops[0] <= starts[0]:
        raise ValueError("Expected exactly one valid Movie start and stop")
    return extract_intervals(source, [(starts[0], stops[0])], "movie", config)


def check_recording_integrity(raw, expected_n_times, config=CONFIG):
    if raw.ch_names != config["channels"] or raw.n_times != expected_n_times:
        raise ValueError("Unexpected channel ordering or sample count")
    if not np.isclose(raw.info["sfreq"], config["sfreq"]) or raw.info["bads"]:
        raise ValueError("Unexpected sample frequency or remaining bad-channel flags")
    montage = raw.get_montage()
    if montage is None:
        raise ValueError("Recording has no electrode montage")
    positions = montage.get_positions()["ch_pos"]
    if any(ch not in positions or not np.isfinite(positions[ch]).all() for ch in raw.ch_names):
        raise ValueError("Missing or invalid electrode geometry")
    data = raw.get_data()
    if not np.isfinite(data).all():
        raise ValueError("Cleaned EEG contains non-finite samples")
    mean_error = float(np.max(np.abs(data.mean(axis=0))))
    if mean_error > AVG_REF_TOLERANCE_V:
        raise ValueError(f"Average reference inconsistent: {mean_error:.3g} V")
    return data, mean_error


def calculate_amplitude_diagnostics(data_uv, sfreq):
    absolute = np.abs(data_uv)
    result = {"global_min_uV": float(data_uv.min()), "global_max_uV": float(data_uv.max()),
              "global_max_abs_uV": float(absolute.max())}
    for threshold in AMPLITUDE_THRESHOLDS_UV:
        above = absolute > threshold
        any_above = above.any(axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False, any_above, False]))
        longest = max(edges[1::2] - edges[::2], default=0)
        result.update({f"fraction_samples_gt_{threshold}uV": float(above.mean()),
                       f"fraction_timepoints_any_gt_{threshold}uV": float(any_above.mean()),
                       f"n_channels_ever_gt_{threshold}uV": int(above.any(axis=1).sum()),
                       f"longest_run_any_gt_{threshold}uV_ms": float(longest / sfreq * 1000)})
    return result


def calculate_local_residuals(data_uv, channels, interpolated, config=CONFIG):
    """Assess each measured electrode against its nearest eligible montage neighbors."""
    positions = mne.channels.make_standard_montage(config["montage"]).get_positions()["ch_pos"]
    sfreq = config["sfreq"]
    width = int(round(2 * sfreq))
    windows = [(start, min(start + width, data_uv.shape[1]))
               for start in range(0, data_uv.shape[1], width)
               if min(width, data_uv.shape[1] - start) >= round(sfreq)]
    if not windows or not set(interpolated).issubset(channels):
        raise ValueError("Invalid diagnostic windows or channel history")
    affected = np.zeros(len(windows), dtype=bool)
    rows = []
    for index, channel in enumerate(channels):
        if channel in interpolated:
            continue
        distances = sorted((np.linalg.norm(positions[channel] - positions[other]), other)
                           for other in channels if other != channel)
        neighbors = [channels.index(other) for _, other in distances[:4] if other not in interpolated]
        if len(neighbors) < 3:
            continue
        residual = np.abs(data_uv[index] - np.median(data_uv[neighbors], axis=0))
        hit = residual >= 1000
        channel_affected = np.array([np.mean(hit[start:stop]) >= 0.05 for start, stop in windows])
        affected |= channel_affected
        rows.append({"channel": channel, "pct_local_ge500uV": float(100 * np.mean(residual >= 500)),
                     "pct_local_ge1000uV": float(100 * hit.mean()),
                     "pct_local_ge5000uV": float(100 * np.mean(residual >= 5000)),
                     "p99_abs_local_uV": float(np.percentile(residual, 99)),
                     "n_usable_neighbors": len(neighbors),
                     "pct_local_affected_windows": float(100 * channel_affected.mean()),
                     "max_abs_local_uV": float(residual.max())})
    if not rows:
        raise ValueError("No measured electrodes with at least three eligible neighbors")
    worst = max(rows, key=lambda row: row["pct_local_ge1000uV"])
    return {"n_windows": len(windows), "n_evaluable_measured_channels": len(rows),
            "pct_any_local_affected_windows": float(100 * affected.mean()),
            "n_channels_local_ge5pct_1k": sum(row["pct_local_ge1000uV"] >= 5 for row in rows),
            "n_channels_local_ge10pct_1k": sum(row["pct_local_ge1000uV"] >= 10 for row in rows),
            "n_channels_local_ge25pct_1k": sum(row["pct_local_ge1000uV"] >= 25 for row in rows),
            "worst_local_channel": worst["channel"], "worst_pct_local_ge1000uV": worst["pct_local_ge1000uV"],
            "max_abs_local_uV": max(row["max_abs_local_uV"] for row in rows),
            "max_channel_pct_local_ge500uV": max(row["pct_local_ge500uV"] for row in rows),
            "max_channel_pct_local_ge5000uV": max(row["pct_local_ge5000uV"] for row in rows),
            "local_channel_metrics": json.dumps(rows)}


def assess_recording_quality(raw, expected_n_times, interpolated_channels, config=CONFIG):
    data, mean_error = check_recording_integrity(raw, expected_n_times, config)
    data_uv = data * 1e6
    return {"max_abs_across_channel_mean_v": mean_error,
            **calculate_amplitude_diagnostics(data_uv, config["sfreq"]),
            **calculate_local_residuals(data_uv, raw.ch_names, interpolated_channels, config)}


def assign_review_priority(metrics):
    try:
        count_25 = float(metrics["n_channels_local_ge25pct_1k"])
        count_5 = float(metrics["n_channels_local_ge5pct_1k"])
        pct = float(metrics["pct_any_local_affected_windows"])
        n_windows = float(metrics["n_windows"])
        worst = float(metrics["worst_pct_local_ge1000uV"])
        if not np.isfinite([count_25, count_5, pct, n_windows, worst]).all() or not (0 <= count_25 <= count_5 and 0 <= pct <= 100 and 0 <= worst <= 100 and n_windows > 0):
            raise ValueError("Invalid QC metrics")
    except (KeyError, ValueError, TypeError):
        return "QC_FAILED"
    if count_25 >= 1 or pct >= 50 or count_5 >= 5:
        return "P1_HIGH"
    if count_5 >= 1 or pct >= 10:
        return "P2_MODERATE"
    return "P3_LOWER_CONCERN"


def load_review_decisions(path):
    """Load recording-specific authorized operations, keyed by participant, release and condition."""
    if path is None:
        return {}
    grouped = defaultdict(list)
    for row in read_table(path):
        key = (row["participant_id"], row["release"], row["condition"].lower())
        if not all(key) or key[2] not in CONDITIONS:
            raise ValueError("Invalid review recording identity")
        grouped[key].append(row)
    for key, rows in grouped.items():
        rows.sort(key=lambda row: int(row["operation_order"]))
        if [int(row["operation_order"]) for row in rows] != list(range(len(rows))) or rows[0]["operation"] != "DISPOSITION":
            raise ValueError(f"Invalid review operation sequence for {key}")
        if any(row["operation"] not in {"DISPOSITION", "INTERPOLATE", "REREFERENCE", "ADD_BAD", "EXCLUDE_WINDOW"} for row in rows):
            raise ValueError(f"Unknown review operation for {key}")
        if sum(row["operation"] == "DISPOSITION" for row in rows) != 1:
            raise ValueError(f"Duplicate review disposition for {key}")
        disposition = rows[0]["recording_disposition"]
        if disposition not in {"APPROVED", "EXCLUDED", "REVIEW_REQUIRED"} or rows[0]["analysis_eligible"] != ("YES" if disposition == "APPROVED" else "NO"):
            raise ValueError(f"Invalid review disposition for {key}")
        if disposition != "APPROVED" and len(rows) != 1:
            raise ValueError(f"Unapproved recording has correction operations for {key}")
    return dict(grouped)


def task_intervals_match(expected, actual):
    if len(expected) != len(actual):
        return False
    for a, b in zip(expected, actual):
        for field in ("start_sample_inclusive", "stop_sample_exclusive"):
            if int(a[field]) != int(b[field]):
                return False
        if str(a.get("rest_eo_block_ordinal", "")) != str(b.get("rest_eo_block_ordinal", "")):
            return False
        for field in ("original_task_start_sec", "original_task_stop_sec"):
            if not np.isclose(float(a[field]), float(b[field]), atol=1e-6, rtol=0):
                return False
    return True


def validate_review_donors(raw, previous, targets):
    """Verify the focal interpolation donor criteria for the reviewed source signal."""
    union = set(previous) | set(targets)
    if not union.issubset(raw.ch_names) or len(previous) > 10 or len(targets) > 5 or len(union) > 12:
        raise ValueError("Approved interpolation exceeds the focal review channel limits")
    measured = [ch for ch in raw.ch_names if ch not in previous]
    donors = [ch for ch in measured if ch not in targets]
    data = raw.get_data(picks=measured) * 1e6
    absolute = np.abs(data - np.median(data, axis=0, keepdims=True))
    healthy = {ch for ch, good in zip(measured, (100 * np.mean(absolute > 1000, axis=1) <= 1)
                                      & (100 * np.mean(absolute > 200, axis=1) <= 10)) if good}
    montage = raw.get_montage()
    if montage is None:
        raise ValueError("No montage for approved donor assessment")
    positions = montage.get_positions()["ch_pos"]
    for target in targets:
        nearest = sorted((np.linalg.norm(positions[target] - positions[ch]), ch) for ch in donors)[:6]
        if sum(ch in healthy for _, ch in nearest) < 4:
            raise ValueError(f"Insufficient healthy measured donors for {target}")
    return donors


def interpolate_review_union(raw, previous, targets):
    """Reconstruct the approved union and verify measured-channel preservation."""
    donors = validate_review_donors(raw, previous, targets)
    history = [ch for ch in raw.ch_names if ch in set(previous + targets)]
    before = raw.get_data(picks=donors) * 1e6
    interpolate_channels(raw, history)
    after = raw.get_data(picks=donors) * 1e6
    before -= np.median(before, axis=0, keepdims=True)
    after -= np.median(after, axis=0, keepdims=True)
    if not np.isfinite(after).all() or np.max(np.abs(before - after)) >= 0.01:
        raise ValueError("Approved interpolation changed untouched measured-channel differences")
    return history


def apply_review_decisions(raw, record, task_intervals, decisions):
    """Replay approved P1 operations on a compatible input, with an explicit review gate."""
    history = names(record.get("final_bad_channels"))
    if not decisions:
        return raw, "REVIEW_REQUIRED", "MISSING_P1_DECISION", history, []
    decision = decisions[0]
    try:
        if (decision["participant_id"], decision["release"], decision["condition"].lower()) != recording_key(record):
            raise ValueError("Review recording identity mismatch")
        disposition = decision["recording_disposition"]
        if record.get("computed_priority") != "P1_HIGH":
            raise ValueError("Review priority has changed")
        if disposition != "APPROVED":
            return raw, disposition, "SCIENTIFIC_RECORDING_EXCLUSION" if disposition == "EXCLUDED" else "P1_REVIEW_REQUIRED", history, []
        if (raw.n_times != int(decision["expected_n_times"]) or
                not np.isclose(raw.info["sfreq"], float(decision["expected_sfreq_hz"]), rtol=0, atol=1e-9) or
                raw.ch_names != names(decision["expected_channel_order"]) or
                set(history) != set(names(decision["expected_previous_channels"])) or
                not task_intervals_match(json.loads(decision["expected_task_intervals"]), task_intervals)):
            raise ValueError("Reviewed recording geometry or interpolation history differs")
        # Compare saved ICA and residual summaries when supplied by the reviewer.
        if decision.get("expected_ica_components") and int(record["n_ica_components"]) != int(decision["expected_ica_components"]):
            raise ValueError("Reviewed ICA component count differs")
        if decision.get("expected_ica_components") and set(names(record.get("excluded_components"))) != set(names(decision.get("expected_excluded_components"))):
            raise ValueError("Reviewed ICA exclusions differ")
        for field, expected in json.loads(decision.get("expected_qc") or "{}").items():
            if not np.isclose(float(record[field]), float(expected), rtol=1e-5, atol=1e-6):
                raise ValueError(f"Reviewed residual quality differs in {field}")
        reviewed = raw.copy().load_data()
        explicit_exclusions = []
        for operation in decisions[1:]:
            action = operation["operation"]
            if action == "INTERPOLATE":
                previous = names(operation["expected_previous_channels"])
                targets = names(operation["target_channels"])
                if not targets or set(previous) != set(history) or set(targets) & set(history):
                    raise ValueError("Incompatible approved interpolation history or targets")
                if operation["interpolation_method"] != "spline" or operation["donor_policy"] != "reinterpolate_union":
                    raise ValueError("Unsupported approved interpolation method or donor policy")
                history = interpolate_review_union(reviewed, previous, targets)
            elif action == "REREFERENCE":
                reviewed.set_eeg_reference("average", projection=False, verbose="ERROR")
            elif action in {"ADD_BAD", "EXCLUDE_WINDOW"}:
                start, stop = int(operation["start_sample"]), int(operation["stop_sample_exclusive"])
                if not 0 <= start < stop <= reviewed.n_times:
                    raise ValueError("Review interval outside recording")
                if operation.get("rest_block_ordinal"):
                    block = next((item for item in task_intervals if str(item.get("rest_eo_block_ordinal")) == operation["rest_block_ordinal"]), None)
                    if block is None or (start, stop) != (int(block["start_sample_inclusive"]), int(block["stop_sample_exclusive"])):
                        raise ValueError("Rejected Rest block differs from approved interval")
                if action == "EXCLUDE_WINDOW":
                    explicit_exclusions.append((start, stop))
                else:
                    description = operation["annotation_description"]
                    if not description.upper().startswith("BAD") or description in {"BAD boundary", BAD_DESCRIPTION}:
                        raise ValueError("Invalid review BAD description")
                    sfreq = reviewed.info["sfreq"]
                    # Annotation coordinates are relative to the first sample.
                    added = mne.Annotations([start / sfreq], [(stop - start) / sfreq], [description])
                    if reviewed.first_samp != 0 or reviewed.annotations.orig_time is not None:
                        raise ValueError("Review requires a task-cropped recording with relative annotation times")
                    reviewed.set_annotations(reviewed.annotations + added)
            else:
                raise ValueError(f"Unexpected review operation {action}")
        SegmentAwareEpochSelector(reviewed, record["condition"])
        if (not np.isfinite(reviewed.get_data()).all() or reviewed.info["bads"] or
                np.max(np.abs(reviewed.get_data().mean(axis=0))) > AVG_REF_TOLERANCE_V):
            raise ValueError("Review correction failed structural or reference checks")
        return reviewed, "APPROVED", "", history, explicit_exclusions
    except (KeyError, ValueError, TypeError, RuntimeError) as exc:
        return raw, "REVIEW_REQUIRED", str(exc), names(record.get("final_bad_channels")), []


def save_raw(raw, destination, fmt="single"):
    """Save a new FIF atomically within the processing output directory."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".writing_") as folder:
        temporary = Path(folder) / destination.name
        raw.save(temporary, fmt=fmt, overwrite=False, verbose="ERROR")
        os.replace(temporary, destination)


def input_paths(data_root, subject, release, condition, config):
    task = config[f"{condition}_task"]
    directory = data_root / release / subject / "eeg"
    return directory / f"{subject}_task-{task}_eeg.bdf", directory / f"{subject}_task-{task}_events.tsv"


def input_signature(paths):
    return json.dumps([(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths])


def new_record(subject, release, condition, config):
    return {"subject_id": subject, "release": release, "condition": condition,
            "recording_id": f"{release}|{subject}|{config[f'{condition}_task']}",
            "clean_status": "PENDING", "clean_reason": "", "clean_config": json.dumps(config, sort_keys=True),
            "computed_priority": "", "screen_status": "NOT_SCREENED", "analysis_eligible": "NO"}


def clean_participant(data_root, output, subject, release, config):
    """Detect both conditions before enforcing the participant-level bad-channel rule."""
    records = {condition: new_record(subject, release, condition, config) for condition in CONDITIONS}
    extracted = {}
    intervals = []
    for condition, record in records.items():
        try:
            bdf, events = input_paths(data_root, subject, release, condition, config)
            record["input_signature"] = input_signature((bdf, events))
            source = load_eeg(bdf, config)
            try:
                raw, task_intervals = (extract_rest if condition == "rest" else extract_movie)(source, events, config)
            finally:
                source.close()
            record.update(n_times=raw.n_times, sfreq_hz=raw.info["sfreq"], channel_order=";".join(raw.ch_names))
            intervals.extend({**item, **{field: record[field] for field in ("recording_id", "subject_id", "release", "condition")}}
                             for item in task_intervals)
            detection = detect_bad_channels(raw)
            record.update(initial_bad_channels=";".join(detection["bad_channels"]),
                          detector_status=detection["status"], detector_reason=detection["reason"],
                          channel_decisions=json.dumps(detection["decisions"]))
            if detection["status"] != "SUCCESS":
                record.update(clean_status=detection["status"], clean_reason=detection["reason"])
            else:
                extracted[condition] = (raw, detection["bad_channels"])
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            record.update(clean_status="INPUT_OR_DETECTOR_ERROR", clean_reason=str(exc))
    if len(extracted) != len(CONDITIONS):
        for record in records.values():
            if record["clean_status"] == "PENDING":
                record.update(clean_status="PAIR_DETECTION_INCOMPLETE", clean_reason="Both conditions must pass channel detection")
        return list(records.values()), intervals
    union = set().union(*(bads for _, bads in extracted.values()))
    for record in records.values():
        record["initial_union_bad_count"] = len(union)
    if len(union) >= config["bad_channel_union_limit"]:
        for record in records.values():
            record.update(clean_status="EXCESSIVE_INITIAL_BAD_CHANNEL_UNION", clean_reason="Participant bad-channel union reached eligibility limit")
        return list(records.values()), intervals
    for condition, (raw, bads) in extracted.items():
        record = records[condition]
        try:
            cleaned, summary = clean_with_ica(raw, bads)
            record.update(final_bad_channels=";".join(summary["final_bad_channels"]),
                          n_ica_components=summary["n_components"], ica_iterations=summary["ica_iterations"],
                          excluded_components=";".join(map(str, summary["excluded_components"])),
                          ica_refits=json.dumps(summary["refits"]), unresolved_ica_channels=";".join(summary["unresolved_channels"]),
                          iclabel_probabilities=json.dumps(summary["iclabel_probabilities"]),
                          iclabel_classes=";".join(ICLABEL_CLASSES),
                          iclabel_labels=";".join(ICLABEL_CLASSES[int(np.argmax(probabilities))]
                                                  for probabilities in summary["iclabel_probabilities"]))
            check_recording_integrity(cleaned, raw.n_times, config)
            destination = own_cleaned_path(output / "cleaned_eeg" / subject / f"{condition}_clean_raw.fif", output)
            save_raw(cleaned, destination)
            record["cleaned_fif_path"] = str(destination)
            # QC measures the stored single-precision analysis signal.
            saved = mne.io.read_raw_fif(destination, preload=True, verbose="ERROR")
            try:
                metrics = assess_recording_quality(saved, raw.n_times, summary["final_bad_channels"], config)
                record.update(metrics, computed_priority=assign_review_priority(metrics))
            finally:
                saved.close()
            record.update(clean_status=summary["status"], clean_reason="" if summary["status"] == "SUCCESS" else "ICA safeguards unresolved")
        except Exception as exc:
            record.update(clean_status="CLEANING_ERROR", clean_reason=f"{type(exc).__name__}: {exc}")
    final_union = set().union(*(set(names(record.get("final_bad_channels"))) for record in records.values()))
    for record in records.values():
        record["final_union_bad_count"] = len(final_union)
        if len(final_union) >= config["bad_channel_union_limit"]:
            record.update(clean_status="EXCESSIVE_FINAL_BAD_CHANNEL_UNION", clean_reason="Final bad-channel union reached eligibility limit")
    if any(record["clean_status"] == "CLEANING_ERROR" for record in records.values()):
        for record in records.values():
            if record["clean_status"] == "SUCCESS":
                record.update(clean_status="PAIR_ICA_INCOMPLETE", clean_reason="Both conditions must complete ICA for paired channel eligibility")
    return list(records.values()), intervals


def build_inclusion_registry(record, windows, morphology=None, autoreject=None, explicit_exclusions=()):
    """Create one final decision per task-aligned window from its applicable scientific pathway."""
    rows = []
    for index, window in enumerate(windows):
        row = {**window, **{key: record[key] for key in ("subject_id", "release", "condition", "recording_id")}}
        row.update(window_id=f"{record['subject_id']}|{record['condition']}|{index:03d}",
                   stratum=record.get("computed_priority", ""), processing_pathway=record.get("processing_pathway", ""),
                   scientific_disposition=record.get("scientific_disposition", ""),
                   canonical_fif_path=record.get("screened_fif_path") or record.get("cleaned_fif_path", ""),
                   final_analysis_action="EXCLUDE", acceptance_basis="", exclusion_reason="", participant_paired_eligible="NO")
        if morphology is not None:
            row.update(morphology[index])
        if autoreject is not None:
            row.update(autoreject[index])
        row.setdefault("morphology_decision", "")
        row.setdefault("autoreject_decision", "")
        start, stop = window["start_sample_inclusive"], window["stop_sample_exclusive"]
        if record.get("analysis_eligible") != "YES":
            reason = record.get("screen_reason") or record.get("clean_reason") or "RECORDING_INELIGIBLE"
        elif window["positive_bad_overlap_sec"] > 0:
            reason = "POSITIVE_BAD_OVERLAP"
        elif any(max(start, a) < min(stop, b) for a, b in explicit_exclusions):
            reason = "EXCLUDED_APPROVED_SCIENTIFIC_EVIDENCE"
        elif record.get("processing_pathway") == "P1":
            if record.get("scientific_disposition") == "APPROVED":
                row.update(final_analysis_action="ACCEPT", acceptance_basis="P1_SCIENTIFIC_REVIEW")
                reason = ""
            else:
                reason = "P1_REVIEW_REQUIRED"
        else:
            action, reason = apply_consensus(row["morphology_decision"], row["autoreject_decision"], window["positive_bad_overlap_sec"])
            row["final_analysis_action"] = action
            if action == "ACCEPT":
                row["acceptance_basis"] = "P2P3_AUTOMATED_QC_CONSENSUS"
        row["exclusion_reason"] = reason
        rows.append(row)
    return rows


def screen_record(record, intervals, reviews, output, config):
    record = dict(record)
    record.update(screen_status="EXCLUDED", screen_reason="", scientific_disposition="", analysis_eligible="NO",
                  processing_pathway="", screened_fif_path="", export_status="", analysis_fif_path="",
                  export_reason="", reviewed_interpolated_channels="")
    if not record.get("cleaned_fif_path"):
        record["screen_reason"] = record.get("clean_status", "MISSING_CLEANED_RECORDING")
        return record, []
    raw = None
    try:
        raw = mne.io.read_raw_fif(record["cleaned_fif_path"], preload=True, verbose="ERROR")
        windows = create_windows(raw, record["condition"], intervals, config["window_seconds"])
        if record["clean_status"] != "SUCCESS" or record.get("computed_priority") not in {"P1_HIGH", "P2_MODERATE", "P3_LOWER_CONCERN"}:
            record["screen_reason"] = record["clean_status"] if record["clean_status"] != "SUCCESS" else "QC_FAILED"
            return record, build_inclusion_registry(record, windows)
        check_recording_integrity(raw, int(record["n_times"]), config)
        decision_rows = reviews.get(recording_key(record), [])
        # Existing P1 decisions require a compatible reviewed input. A changed
        # priority preserves the P1 review requirement until the decision is revisited.
        if record["computed_priority"] == "P1_HIGH" or decision_rows:
            record["processing_pathway"] = "P1"
            reviewed, disposition, reason, history, exclusions = apply_review_decisions(raw, record, intervals, decision_rows)
            record.update(scientific_disposition=disposition, screen_reason=reason)
            if disposition == "APPROVED":
                destination = own_cleaned_path(output / "cleaned_eeg" / record["subject_id"] / f"{record['condition']}_reviewed_raw.fif", output)
                expected = SegmentAwareEpochSelector(reviewed, record["condition"])
                save_raw(reviewed, destination)
                saved = mne.io.read_raw_fif(destination, preload=False, verbose="ERROR")
                try:
                    check_recording_integrity(saved, raw.n_times, config)
                    actual = SegmentAwareEpochSelector(saved, record["condition"])
                    if Counter(expected.positive_bad_intervals) != Counter(actual.positive_bad_intervals) or expected.rest_joins != actual.rest_joins:
                        raise ValueError("Saved P1 review annotation intervals differ")
                    windows = create_windows(saved, record["condition"], intervals, config["window_seconds"])
                    valid_intervals = {(row["start_sample_inclusive"], row["stop_sample_exclusive"]) for row in windows}
                    if any(interval not in valid_intervals for interval in exclusions):
                        raise ValueError("Explicit review exclusion is outside the task window grid")
                finally:
                    saved.close()
                record.update(screen_status="COMPLETE", analysis_eligible="YES", screened_fif_path=str(destination),
                              reviewed_interpolated_channels=";".join(history))
            else:
                record["screen_status"] = disposition
            return record, build_inclusion_registry(record, windows, explicit_exclusions=exclusions)
        record["processing_pathway"] = "P2" if record["computed_priority"] == "P2_MODERATE" else "P3"
        record["screened_fif_path"] = record["cleaned_fif_path"]
        if not windows:
            record["screen_reason"] = "NO_COMPLETE_TASK_WINDOWS"
            return record, []
        epochs, diagnostic, info = measured_epochs(raw, windows, names(record["final_bad_channels"]))
        overlap = [row["positive_bad_overlap_sec"] for row in windows]
        morphology = screen_morphology(diagnostic, overlap)
        try:
            ar = screen_autoreject(epochs, diagnostic, info, overlap)
        except Exception as exc:
            ar = [{"autoreject_decision": "INSUFFICIENT_EVIDENCE"} for _ in windows]
            record["screen_reason"] = f"AUTOREJECT_ERROR: {type(exc).__name__}: {exc}"
        if all(row["autoreject_decision"] == "INSUFFICIENT_EVIDENCE" for row in ar):
            record.update(screen_status="INSUFFICIENT_EVIDENCE", screen_reason=record["screen_reason"] or "INSUFFICIENT_CALIBRATION_EPOCHS")
        else:
            record.update(screen_status="COMPLETE", analysis_eligible="YES")
        return record, build_inclusion_registry(record, windows, morphology, ar)
    except Exception as exc:
        record.update(screen_status="SCREENING_ERROR", screen_reason=f"{type(exc).__name__}: {exc}", analysis_eligible="NO")
        if record.get("processing_pathway") == "P1":
            record.update(screen_status="REVIEW_REQUIRED", scientific_disposition="REVIEW_REQUIRED", screened_fif_path="")
        return record, build_inclusion_registry(record, locals().get("windows", []))
    finally:
        if raw is not None:
            raw.close()


def select_paired_participants(records, windows, config=CONFIG):
    counts = Counter((row["subject_id"], row["release"], row["condition"])
                     for row in windows if row["final_analysis_action"] == "ACCEPT")
    eligibility = {recording_key(row): row.get("analysis_eligible") == "YES" for row in records}
    roster = []
    for subject, release in sorted({participant_key(row) for row in records}):
        rest, movie = (counts[subject, release, condition] for condition in CONDITIONS)
        valid = all(eligibility.get((subject, release, condition), False) for condition in CONDITIONS)
        enough = all(count >= config["minimum_windows"] and count * config["window_seconds"] >= config["minimum_duration_sec"]
                     for count in (rest, movie))
        reason = "" if valid and enough else ("RECORDING_INELIGIBLE" if not valid else "INSUFFICIENT_ACCEPTED_WINDOWS")
        roster.append({"subject_id": subject, "release": release, "rest_accepted_window_count": rest,
                       "movie_accepted_window_count": movie, "rest_accepted_duration_seconds": rest * config["window_seconds"],
                       "movie_accepted_duration_seconds": movie * config["window_seconds"],
                       "paired_eligible": "YES" if valid and enough else "NO", "participant_level_exclusion_reason": reason})
    paired_keys = {participant_key(row) for row in roster if row["paired_eligible"] == "YES"}
    for row in windows:
        row["participant_paired_eligible"] = "YES" if participant_key(row) in paired_keys else "NO"
    return roster


def merge_intervals(intervals, n_times):
    merged = []
    for start, stop in sorted(intervals):
        if not 0 <= start < stop <= n_times or (merged and start < merged[-1][1]):
            raise ValueError("Invalid or overlapping accepted intervals")
        if merged and start == merged[-1][1]:
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    return merged


def excluded_complement(accepted, n_times):
    excluded = []
    cursor = 0
    for start, stop in accepted:
        if start > cursor:
            excluded.append((cursor, start))
        cursor = stop
    if cursor < n_times:
        excluded.append((cursor, n_times))
    return excluded


def annotation_samples(raw):
    sfreq = raw.info["sfreq"]
    return Counter((str(desc), round((float(onset) - raw.first_time) * sfreq),
                    round((float(onset) - raw.first_time + float(duration)) * sfreq), tuple(channels))
                   for onset, duration, desc, channels in zip(raw.annotations.onset, raw.annotations.duration,
                                                                raw.annotations.description, raw.annotations.ch_names))


def export_analysis_eeg(source_path, destination, condition, windows):
    """Preserve the continuous signal and encode the complement of accepted windows."""
    if Path(source_path).resolve() == Path(destination).resolve():
        raise ValueError("Analysis export must use a different file from the cleaned EEG")
    raw = mne.io.read_raw_fif(source_path, preload=False, verbose="ERROR")
    try:
        selector = SegmentAwareEpochSelector(raw, condition)
        bounds = [(int(row["start_sample_inclusive"]), int(row["stop_sample_exclusive"])) for row in windows]
        if not bounds or any(not selector.decide(start, stop).accepted for start, stop in bounds):
            raise ValueError("At least one requested accepted interval is invalid")
        accepted = merge_intervals(bounds, raw.n_times)
        excluded = excluded_complement(accepted, raw.n_times)
        original = annotation_samples(raw)
        if any(item[0] == BAD_DESCRIPTION for item in original):
            raise ValueError("Source already contains analysis exclusion annotations")
        old = raw.annotations
        sfreq = raw.info["sfreq"]
        offset = 0 if old.orig_time is None else raw.first_time
        old_onsets = [float(x) - raw.first_time + offset for x in old.onset]
        raw.set_annotations(mne.Annotations(
            old_onsets + [offset + (start + 0.25) / sfreq for start, _ in excluded],
            list(old.duration) + [(stop - start - 0.5) / sfreq for start, stop in excluded],
            list(old.description) + [BAD_DESCRIPTION] * len(excluded), orig_time=old.orig_time,
            ch_names=[tuple(x) for x in old.ch_names] + [tuple()] * len(excluded)), emit_warning=False)
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".export_") as folder:
            temporary = Path(folder) / destination.name
            raw.save(temporary, fmt=raw.orig_format, verbose="ERROR")
            saved = mne.io.read_raw_fif(temporary, preload=False, verbose="ERROR")
            try:
                expected = original + Counter((BAD_DESCRIPTION, start, stop, ()) for start, stop in excluded)
                if annotation_samples(saved) != expected or saved.first_samp != raw.first_samp or saved.n_times != raw.n_times or saved.ch_names != raw.ch_names or saved.info["sfreq"] != raw.info["sfreq"]:
                    raise ValueError("Export changed expected annotations or recording geometry")
                for start in range(0, raw.n_times, 10000):
                    stop = min(start + 10000, raw.n_times)
                    if not np.array_equal(raw.get_data(start=start, stop=stop), saved.get_data(start=start, stop=stop)):
                        raise ValueError("Export changed EEG samples")
                validated = SegmentAwareEpochSelector(saved, condition)
                if any(not validated.decide(start, stop).accepted for start, stop in bounds):
                    raise ValueError("Exported accepted interval is blocked by annotations")
                if any(validated.decide(start, stop).accepted for start, stop in excluded):
                    raise ValueError("Exported excluded interval was not blocked")
            finally:
                saved.close()
            os.replace(temporary, destination)
    finally:
        raw.close()


def read_participant_ids(path):
    if path is None:
        return set()
    path = Path(path)
    if path.suffix.lower() in {".csv", ".tsv"}:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
            column = next((name for name in ("participant_id", "subject_id", "subject") if name in (reader.fieldnames or [])), None)
            if column is None:
                raise ValueError(f"No participant identifier column in {path}")
            return {row[column].strip() for row in reader if row.get(column, "").strip()}
    return {line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")}


def discover_participants(root):
    participants = []
    for release in sorted(root.iterdir()):
        if release.is_dir():
            participants.extend((folder.name, release.name) for folder in release.iterdir()
                                if folder.is_dir() and (folder / "eeg").is_dir())
    if len({subject for subject, _ in participants}) != len(participants):
        raise ValueError("Participant IDs must be unique across selected releases")
    return sorted(participants)


def protect_output(output, data_root, stage):
    """Require a dedicated output directory created for this workflow."""
    if any(path.name in {"cleaned_eeg", "final_analysis_eeg"} for path in (output, *output.parents)):
        raise ValueError("Use a separate processing output directory")
    if data_root and (output.is_relative_to(data_root) or data_root.is_relative_to(output)):
        raise ValueError("Input and output directories must be separate")
    table = output / "recordings.csv"
    if output.exists() and any(output.iterdir()):
        if not table.is_file():
            raise ValueError("Existing output directory does not contain preprocessing metadata")
        with table.open(newline="") as handle:
            fields = csv.DictReader(handle).fieldnames or []
        if not set(RECORD_FIELDS).issubset(fields):
            raise ValueError("Existing recording table is incompatible with this pipeline")
    elif stage in {"screen", "export"}:
        raise ValueError("Run the clean stage before screening or export")
    output.mkdir(parents=True, exist_ok=True)
    for directory in (output / "cleaned_eeg", output / "records"):
        if not directory.resolve().is_relative_to(output):
            raise ValueError("EEG output subdirectory resolves outside the processing directory")
    if not table.exists():
        write_table(table, [], RECORD_FIELDS)


def own_cleaned_path(path, output):
    path = Path(path).resolve()
    if not path.is_relative_to(output.resolve() / "cleaned_eeg"):
        raise ValueError("Cached cleaned EEG is outside the configured output directory")
    return path


def reusable_pair(records, intervals, data_root, output, subject, release, config):
    """Validate both condition intermediates before reusing a completed clean stage."""
    if len(records) != 2 or {row["condition"] for row in records} != set(CONDITIONS):
        return False
    try:
        for row in records:
            if row.get("clean_status") != "SUCCESS" or row["clean_config"] != json.dumps(config, sort_keys=True):
                return False
            paths = input_paths(data_root, subject, release, row["condition"], config)
            if row["input_signature"] != input_signature(paths):
                return False
            path = own_cleaned_path(row["cleaned_fif_path"], output)
            raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
            try:
                check_recording_integrity(raw, int(row["n_times"]), config)
                if not set(names(row["final_bad_channels"])).issubset(raw.ch_names):
                    return False
                create_windows(raw, row["condition"], intervals[row["recording_id"]], config["window_seconds"])
            finally:
                raw.close()
    except (OSError, KeyError, RuntimeError, ValueError, TypeError):
        return False
    return True


def read_stage_tables(output):
    tables = []
    for filename in ("recordings.csv", "task_intervals.csv", "model_input_manifest.csv"):
        path = output / filename
        tables.append(read_table(path) if path.exists() else [])
    for table, key in ((tables[0], "recording_id"), (tables[2], "window_id")):
        if len({row[key] for row in table}) != len(table):
            raise ValueError(f"Duplicate {key} in cached stage table")
    # Window construction and export use integer positions throughout.
    for row in tables[1] + tables[2]:
        for field in ("start_sample_inclusive", "stop_sample_exclusive"):
            row[field] = int(row[field])
    for row in tables[2]:
        row["positive_bad_overlap_sec"] = float(row["positive_bad_overlap_sec"])
    return tables


def persist_stage_tables(output, records, intervals, windows, config):
    roster = select_paired_participants(records, windows, config)
    write_table(output / "recordings.csv", records, RECORD_FIELDS)
    write_table(output / "task_intervals.csv", intervals, INTERVAL_FIELDS)
    write_table(output / "model_input_manifest.csv", windows, WINDOW_FIELDS)
    write_table(output / "final_participants.csv", roster, PARTICIPANT_FIELDS)
    paired = [row for row in roster if row["paired_eligible"] == "YES"]
    identities = {recording_key(row): row["recording_id"] for row in records}
    for row in paired:
        for condition in CONDITIONS:
            row[f"{condition}_recording_id"] = identities[row["subject_id"], row["release"], condition]
    write_table(output / "paired_eligible_participants.csv", paired,
                (*PARTICIPANT_FIELDS, "rest_recording_id", "movie_recording_id"))
    return roster


def invalidate_exports(output, subjects):
    # Only remove generated analysis exports that are superseded by new stage results.
    for subject, _ in subjects:
        for condition in CONDITIONS:
            path = output / "records" / subject / f"{condition}_final_raw.fif"
            if path.is_file() and path.resolve().is_relative_to((output / "records").resolve()):
                path.unlink()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="HBN release directories containing participant EEG")
    parser.add_argument("--output-dir", type=Path, required=True, help="Dedicated preprocessing output directory")
    parser.add_argument("--stage", choices=("clean", "screen", "export", "all"), default="all")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--participant", nargs="+", help="One or more participant identifiers")
    selection.add_argument("--participants-file", type=Path, help="Participant identifiers in text, CSV or TSV")
    selection.add_argument("--all-participants", action="store_true", help="Explicitly select all available participants")
    parser.add_argument("--exclude-participants-file", type=Path, help="Optional study-specific participant exclusions")
    parser.add_argument("--review-decisions", type=Path, help="External authorized P1 scientific-review decision CSV")
    parser.add_argument("--reuse", action="store_true", help="Reuse compatible clean-stage intermediates")
    parser.add_argument("--montage", default=CONFIG["montage"])
    parser.add_argument("--reference-channel", default=CONFIG["reference_channel"])
    parser.add_argument("--channels", nargs="+", help="Ordered EEG electrode names")
    parser.add_argument("--rest-task", default=CONFIG["rest_task"])
    parser.add_argument("--movie-task", default=CONFIG["movie_task"])
    parser.add_argument("--eyes-open", default=CONFIG["eyes_open"])
    parser.add_argument("--eyes-close", default=CONFIG["eyes_close"])
    parser.add_argument("--event-boundary", default=CONFIG["event_boundary"])
    parser.add_argument("--movie-start", default=CONFIG["movie_start"])
    parser.add_argument("--movie-stop", default=CONFIG["movie_stop"])
    parser.add_argument("--event-column", default=CONFIG["event_column"])
    parser.add_argument("--onset-column", default=CONFIG["onset_column"])
    parser.add_argument("--sfreq", type=float, default=CONFIG["sfreq"])
    parser.add_argument("--window-seconds", type=float, default=CONFIG["window_seconds"])
    return parser.parse_args()


def main():
    args = parse_args()
    config = dict(CONFIG)
    for name in ("montage", "reference_channel", "rest_task", "movie_task", "eyes_open", "eyes_close", "event_boundary",
                 "movie_start", "movie_stop", "event_column", "onset_column", "sfreq", "window_seconds"):
        config[name] = getattr(args, name)
    if args.channels:
        config["channels"] = args.channels
    if config["sfreq"] != 100 or config["window_seconds"] != 4 or config["rest_blocks"] != 5:
        raise ValueError("The specified scientific screening rules require 100 Hz, four-second windows and five Rest blocks")
    if len(set(config["channels"])) != len(config["channels"]) or config["reference_channel"] in config["channels"]:
        raise ValueError("Channel selection must be unique and exclude the acquisition reference")
    output = args.output_dir.resolve()
    data_root = args.data_root.resolve() if args.data_root else None
    if args.stage in {"clean", "all"} and (data_root is None or not data_root.is_dir()):
        raise ValueError("A valid --data-root is required for cleaning")
    protect_output(output, data_root, args.stage)
    records, intervals, windows = read_stage_tables(output)
    available = discover_participants(data_root) if args.stage in {"clean", "all"} else sorted({participant_key(row) for row in records})
    wanted = set(args.participant or []) | read_participant_ids(args.participants_file)
    if wanted - {subject for subject, _ in available}:
        raise ValueError("Selected participant IDs absent from input or cached stage: " + ", ".join(sorted(wanted - {subject for subject, _ in available})))
    selected = [key for key in available if args.all_participants or key[0] in wanted]
    if not selected:
        raise ValueError("No participants selected")
    excluded = read_participant_ids(args.exclude_participants_file)
    selected_set = set(selected)
    if args.stage in {"clean", "all"}:
        old_records = defaultdict(list)
        old_intervals = defaultdict(list)
        for row in records:
            old_records[participant_key(row)].append(row)
        for row in intervals:
            old_intervals[row["recording_id"]].append(row)
        for index, (subject, release) in enumerate(selected, 1):
            pair = (subject, release)
            if subject not in excluded and args.reuse and reusable_pair(old_records[pair], old_intervals, data_root, output, subject, release, config):
                print(f"{subject}: reused clean stage", flush=True)
                continue
            if subject in excluded:
                fresh = [dict(new_record(subject, release, condition, config), clean_status="STUDY_EXCLUDED",
                              clean_reason="Participant exclusion list") for condition in CONDITIONS]
                task_intervals = []
            else:
                fresh, task_intervals = clean_participant(data_root, output, subject, release, config)
            records = [row for row in records if participant_key(row) != pair] + fresh
            intervals = [row for row in intervals if participant_key(row) != pair] + task_intervals
            windows = [row for row in windows if participant_key(row) != pair]
            invalidate_exports(output, [pair])
            if index % 20 == 0 or index == len(selected):
                persist_stage_tables(output, records, intervals, windows, config)
            print(f"{subject}: " + ", ".join(f"{row['condition']} {row['clean_status']}" for row in fresh), flush=True)
        persist_stage_tables(output, records, intervals, windows, config)
    if args.stage in {"screen", "all"}:
        reviews = load_review_decisions(args.review_decisions)
        by_record = defaultdict(list)
        for row in intervals:
            by_record[row["recording_id"]].append(row)
        for index, (subject, release) in enumerate(selected, 1):
            pair = (subject, release)
            updated, new_windows = [], []
            for row in records:
                if participant_key(row) != pair:
                    updated.append(row)
                    continue
                if row["clean_config"] != json.dumps(config, sort_keys=True):
                    raise ValueError(f"Clean-stage settings differ for {subject}; rerun clean or use matching settings")
                if subject in excluded:
                    updated.append(dict(row, screen_status="STUDY_EXCLUDED", screen_reason="Participant exclusion list", analysis_eligible="NO"))
                    continue
                if row.get("cleaned_fif_path"):
                    own_cleaned_path(row["cleaned_fif_path"], output)
                result, decisions = screen_record(row, by_record[row["recording_id"]], reviews, output, config)
                updated.append(result)
                new_windows.extend(decisions)
                print(f"{subject} {row['condition']}: {result['screen_status']}", flush=True)
            records = updated
            windows = [row for row in windows if participant_key(row) != pair] + new_windows
            invalidate_exports(output, [pair])
            if index % 20 == 0 or index == len(selected):
                persist_stage_tables(output, records, intervals, windows, config)
    if args.stage in {"export", "all"}:
        accepted_by_record = defaultdict(list)
        for row in windows:
            if row["subject_id"] in excluded and participant_key(row) in selected_set:
                row.update(final_analysis_action="EXCLUDE", acceptance_basis="", exclusion_reason="STUDY_EXCLUDED")
            if row["final_analysis_action"] == "ACCEPT":
                accepted_by_record[row["recording_id"]].append(row)
        for row in records:
            if participant_key(row) not in selected_set:
                continue
            if row["clean_config"] != json.dumps(config, sort_keys=True):
                raise ValueError("Export settings differ from cleaning settings")
            if row["subject_id"] in excluded:
                row.update(screen_status="STUDY_EXCLUDED", analysis_eligible="NO")
            if row.get("screen_status") == "NOT_SCREENED":
                raise ValueError(f"Screen {row['subject_id']} {row['condition']} before export")
            accepted = accepted_by_record[row["recording_id"]]
            destination = (output / "records" / row["subject_id"] / f"{row['condition']}_final_raw.fif").resolve()
            if not destination.is_relative_to(output / "records"):
                raise ValueError("Analysis EEG destination resolves outside the output directory")
            if row.get("analysis_eligible") != "YES" or len(accepted) < config["minimum_windows"] or len(accepted) * config["window_seconds"] < config["minimum_duration_sec"]:
                if destination.is_file():
                    destination.unlink()
                row.update(export_status="NOT_ELIGIBLE", analysis_fif_path="")
                continue
            try:
                source = own_cleaned_path(row["screened_fif_path"], output)
                export_analysis_eeg(source, destination, row["condition"], accepted)
                row.update(export_status="COMPLETE", analysis_fif_path=str(destination))
            except (OSError, RuntimeError, ValueError) as exc:
                row.update(export_status="EXPORT_ERROR", export_reason=str(exc), analysis_fif_path="")
                print(f"{row['subject_id']} {row['condition']} export failed: {exc}", flush=True)
        roster = persist_stage_tables(output, records, intervals, windows, config)
        if any(row.get("export_status") == "EXPORT_ERROR" for row in records if participant_key(row) in selected_set):
            raise RuntimeError("One or more analysis EEG exports failed; see recordings.csv")
    else:
        roster = persist_stage_tables(output, records, intervals, windows, config)
    print("Recording cleaning status counts:", dict(Counter(row["clean_status"] for row in records)))
    print("Recording screening status counts:", dict(Counter(row.get("screen_status", "") for row in records)))
    print("Window decisions:", dict(Counter(row["final_analysis_action"] for row in windows)))
    print("Paired participants:", sum(row["paired_eligible"] == "YES" for row in roster))


if __name__ == "__main__":
    main()
