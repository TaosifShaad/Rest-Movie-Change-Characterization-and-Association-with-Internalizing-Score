"""Extract conventional spectral features from accepted paired EEG windows."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

HERE = Path(__file__).resolve().parent
DEFAULT_PREPROCESSING = HERE.parent / "results" / "simplified_preprocessing"
DEFAULT_FEATURES = HERE.parent / "results" / "spectral_features"
sys.path.insert(0, str(HERE.parent / "preprocessing"))
from final_continuous_eeg_segment_epoching_v01 import SegmentAwareEpochSelector

FS = 100.0
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
REGIONS = ["frontal", "central", "parietal", "occipital", "ltemporal", "rtemporal"]


def psd(x):
    f, p = welch(x, fs=FS, window="hann", nperseg=200, noverlap=100, detrend="constant",
                 scaling="density", axis=-1)
    return f, p


def bandpower(f, p):
    df = f[1] - f[0]
    bp = np.stack([p[..., (f >= lo) & (f < hi)].sum(-1) * df for lo, hi in BANDS.values()], -1)
    tot = p[..., (f >= 1) & (f < 30)].sum(-1) * df
    if np.any(tot <= 0) or not np.isfinite(bp).all() or np.any(bp <= 0):
        raise ValueError("Band power must be finite and positive")
    return bp, bp / tot[..., None]


def self_test():
    t = np.arange(400) / FS
    A = 10e-6
    x = A * np.sin(2 * np.pi * 10 * t)
    f, p = psd(x)
    bp, rel = bandpower(f, p)
    assert abs(bp[2] / (A ** 2 / 2) - 1) < 0.02, bp           # alpha holds a 10 Hz sinusoid's power
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1e-5, 400)
    f, p = psd(w)
    assert abs(p.sum() * (f[1] - f[0]) / w.var() - 1) < 0.15     # Parseval (Welch, white noise)
    return True


def regions_from_positions(raw):
    pos = raw.get_montage().get_positions()["ch_pos"]
    lab = []
    for c in raw.ch_names:
        x, y, z = np.asarray(pos[c]) * 100  # cm, head frame: x right, y anterior, z up
        if z < 0:
            lab.append("excluded_low")
        elif y > 4:
            lab.append("frontal")
        elif y <= -7:
            lab.append("occipital")
        elif x <= -6.5:
            lab.append("ltemporal")
        elif x >= 6.5:
            lab.append("rtemporal")
        elif y >= -2:
            lab.append("central")
        else:
            lab.append("parietal")
    return np.array(lab)



CONDITIONS = ("rest", "movie")
NOMINAL_MOVIE_DURATION = 203.06
MOVIE_DURATION_TOLERANCE = 0.5


def select_subjects(roster, participants=None, participants_file=None):
    subjects = sorted(roster)
    if any(Path(s).name != s or s in {".", ".."} for s in subjects):
        raise ValueError("Invalid participant identifier")
    if participants_file:
        path = Path(participants_file)
        if path.suffix == ".csv":
            frame = pd.read_csv(path, dtype=str)
            column = "subject_id" if "subject_id" in frame else "participant_id"
            requested = set(frame[column].dropna())
        else:
            requested = set(path.read_text().split())
    elif participants is not None:
        requested = set(participants)
    else:
        return subjects
    if not requested or not requested.issubset(subjects):
        raise ValueError("Empty selection or participant absent from eligible roster")
    return [s for s in subjects if s in requested]


def load_windows(manifest_path, paired_path, participants=None, participants_file=None):
    manifest = pd.read_csv(manifest_path)
    roster = pd.read_csv(paired_path, dtype={"subject_id": str})
    if roster.empty or roster.subject_id.isna().any() or not roster.subject_id.is_unique:
        raise ValueError("Invalid paired participant roster")
    subjects = select_subjects(roster.subject_id, participants, participants_file)
    if any(Path(s).name != s or s in {".", ".."} for s in subjects):
        raise ValueError("Invalid participant ID")
    windows = manifest[manifest.subject_id.isin(subjects) & manifest.final_analysis_action.eq("ACCEPT")
                       & manifest.participant_paired_eligible.eq("YES") & manifest.condition.isin(CONDITIONS)].copy()
    if windows.window_id.isna().any() or not windows.window_id.is_unique:
        raise ValueError("Missing or duplicate accepted window IDs")
    for field in ("start_sample_inclusive", "stop_sample_exclusive", "sfreq_hz"):
        values = pd.to_numeric(windows[field], errors="raise")
        if not np.isfinite(values).all() or not (values == values.astype(int)).all():
            raise ValueError(f"Invalid coordinates: {field}")
        windows[field] = values.astype(int)
    if not (windows.sfreq_hz.eq(FS).all() and windows.start_sample_inclusive.ge(0).all()
            and (windows.stop_sample_exclusive-windows.start_sample_inclusive).eq(400).all()
            and windows.positive_bad_overlap_sec.eq(0).all()):
        raise ValueError("Expected complete zero-BAD 400-sample windows at 100 Hz")
    counts = windows.groupby(["subject_id", "condition"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=subjects, columns=CONDITIONS, fill_value=0)
    for condition in CONDITIONS:
        if not np.array_equal(counts[condition], roster.set_index("subject_id").loc[subjects, f"{condition}_accepted_window_count"]):
            raise ValueError("Accepted count differs from paired roster")
    if not counts.ge(5).all().all():
        raise ValueError("Each condition needs at least five accepted windows")
    return subjects, windows


def extract_condition(raw, condition, windows, intervals):
    """Validate task geometry and retrieve each accepted window through the shared helper."""
    selector = SegmentAwareEpochSelector(raw, condition)
    channels = [f"E{i}" for i in range(1, 129)]
    if selector.sfreq != FS or raw.ch_names != channels or raw.info["bads"] or raw.first_samp != 0:
        raise ValueError("Incompatible EEG structure")
    if not np.isfinite(raw.get_data()).all() or np.abs(raw.get_data().mean(axis=0)).max() >= 1e-9:
        raise ValueError("Invalid signal or average reference")
    from final_continuous_eeg_segment_epoching_v01 import create_windows
    geometry = {(w["start_sample_inclusive"], w["stop_sample_exclusive"]): w
                for w in create_windows(raw, condition, intervals.to_dict("records"))}
    windows = windows.sort_values("start_sample_inclusive")
    starts = windows.start_sample_inclusive.to_numpy(int)
    stops = windows.stop_sample_exclusive.to_numpy(int)
    if np.any(starts[1:] < stops[:-1]):
        raise ValueError("Overlapping accepted windows")
    blocks, data = [], []
    for w in windows.itertuples(index=False):
        grid = geometry.get((w.start_sample_inclusive, w.stop_sample_exclusive))
        if grid is None:
            raise ValueError(f"Window outside task grid: {w.window_id}")
        for field in ("original_task_start_sec", "original_task_stop_sec", "cleaned_start_sec", "cleaned_stop_sec"):
            if not np.isfinite(float(getattr(w, field))) or abs(float(getattr(w, field)) - grid[field]) > 0.015:
                raise ValueError(f"Task time mismatch: {w.window_id} ({field})")
        if condition == "rest":
            if int(w.rest_eo_block_ordinal) != int(grid["rest_eo_block_ordinal"]):
                raise ValueError("Rest block mismatch")
            blocks.append(int(w.rest_eo_block_ordinal))
        else:
            blocks.append(int(round(w.start_sample_inclusive / 400)))
        data.append(selector.get_epoch(w.start_sample_inclusive, 400))
    if condition == "movie":
        duration = float(intervals.iloc[0].original_task_stop_sec - intervals.iloc[0].original_task_start_sec)
        if abs(raw.n_times / FS - duration) > 0.02:
            raise ValueError("Movie duration does not match event duration")
    else:
        duration = float((intervals.original_task_stop_sec - intervals.original_task_start_sec).sum())
    f, p = psd(np.stack(data))
    bp, rel = bandpower(f, p)
    return {"bp": bp.astype(np.float32), "rel": rel.astype(np.float32),
            "gpsd": p.mean(1).astype(np.float32), "starts": starts,
            "window_ids": windows.window_id.to_numpy(str), "blocks": np.asarray(blocks),
            "duration_sec": duration}, f, regions_from_positions(raw)


def extract_subject(subject, windows, records_dir, task_intervals, output):
    result = {"subject_id": subject, "release": str(windows.release.iloc[0])}
    if windows.release.nunique() != 1:
        raise ValueError("Inconsistent participant release")
    labels = None
    for condition in CONDITIONS:
        w = windows.loc[windows.condition == condition]
        matching = task_intervals.loc[(task_intervals.subject_id == subject) & (task_intervals.condition == condition)]
        if matching.empty:
            raise ValueError(f"Missing task intervals for {subject} {condition}")
        with mne.io.read_raw_fif(records_dir / subject / f"{condition}_final_raw.fif",
                                 preload=True, verbose="ERROR") as raw:
            features, f, regions = extract_condition(raw, condition, w, matching)
            if labels is not None and not np.array_equal(labels, regions):
                raise ValueError("Rest and Movie region maps differ")
            labels = regions
            result.update({f"{condition}_{key}": value for key, value in features.items()})
            result.update(freqs=f, ch_names=np.asarray(raw.ch_names), regions=regions)
    result["movie_alignment_pass"] = abs(result["movie_duration_sec"] - NOMINAL_MOVIE_DURATION) <= MOVIE_DURATION_TOLERANCE
    dst = output / f"{subject}.npz"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / dst.name
        np.savez_compressed(path, **result)
        os.link(path, dst)  # refuse to replace a previously published archive
    return bool(result["movie_alignment_pass"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preprocessing-dir", type=Path, default=DEFAULT_PREPROCESSING)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--paired-csv", type=Path)
    ap.add_argument("--records-dir", type=Path)
    ap.add_argument("--task-intervals", type=Path)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_FEATURES)
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--participant", nargs="+")
    selection.add_argument("--participants-file", type=Path)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    a = ap.parse_args()
    if not 0 <= a.task_id < a.n_tasks:
        ap.error("Expected 0 <= task-id < n-tasks")
    subjects, windows = load_windows(a.manifest or a.preprocessing_dir / "model_input_manifest.csv",
                                    a.paired_csv or a.preprocessing_dir / "paired_eligible_participants.csv",
                                    a.participant, a.participants_file)
    intervals = pd.read_csv(a.task_intervals or a.preprocessing_dir / "task_intervals.csv")
    records = (a.records_dir or a.preprocessing_dir / "records").resolve()
    out = a.output_dir.resolve()
    if out.is_relative_to(records) or records.is_relative_to(out):
        raise ValueError("Spectral output and EEG directories must be separate")
    selected = subjects[a.task_id::a.n_tasks]
    self_test()
    out.mkdir(parents=True, exist_ok=True)
    groups = dict(tuple(windows.groupby("subject_id")))
    for subject in selected:
        if (out / f"{subject}.npz").exists():
            raise FileExistsError(f"Feature archive already exists for {subject}")
    for subject in selected:
        aligned = extract_subject(subject, groups[subject], records, intervals, out)
        print(f"{subject}: spectra saved; nominal Movie duration pass={aligned}", flush=True)


if __name__ == "__main__":
    main()
