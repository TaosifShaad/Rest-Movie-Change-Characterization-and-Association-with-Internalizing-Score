"""Extract frozen REVE-Base embeddings from paired, accepted HBN EEG windows."""

import argparse
from bisect import bisect_right
import json
import os
from pathlib import Path
import sys
import tempfile

import mne
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
DEFAULT_PREPROCESSING = HERE.parent / "results" / "simplified_preprocessing"
DEFAULT_OUTPUT = HERE.parent / "results" / "spatiotemporal_embeddings_base"
DEFAULT_CACHE = HERE.parent / "results" / "cache_base"
MANIFEST_PATH = DEFAULT_PREPROCESSING / "model_input_manifest.csv"
PAIRED_CSV = DEFAULT_PREPROCESSING / "paired_eligible_participants.csv"
RECORDS_DIR = DEFAULT_PREPROCESSING / "records"
OUTPUT_DIR = DEFAULT_OUTPUT
CACHE_DIR = DEFAULT_CACHE
POSITION_BANK = HERE / "reve_positions_befa5b57.json"
CHECKPOINT_CACHE = None
ALLOW_DOWNLOAD = False

CONDITIONS = ("rest", "movie")
REVE_MODEL_ID = "brain-bzh/reve-base"
REVE_MODEL_REVISION = "dc2a075c287bb2f6c04ee5875bd79535a0f7dba6"
EXPECTED_EMBED_DIM = 512
POSITION_BANK_REVISION = "befa5b57a455b77cf302daf610c2e9ed8140bace"
POSITION_CONVENTION = "official_reve_EGI128_rigid_from_fif_head_metres_v01"
PREPROCESSING_VERSION = "hbn_segment_resample_reve_coordinates_v02"
EXTRACTION_VERSION = "reve_base_spatiotemporal_v01"

sys.path.insert(0, str(HERE.parent / "preprocessing"))
from final_continuous_eeg_segment_epoching_v01 import SegmentAwareEpochSelector


def load_cohort(participants=None, participants_file=None, release_mapping=None):
    manifest = pd.read_csv(MANIFEST_PATH, low_memory=False)
    paired = pd.read_csv(PAIRED_CSV, dtype={"subject_id": str})
    if paired.empty or paired.subject_id.isna().any() or not paired.subject_id.is_unique:
        raise ValueError("Expected a nonempty, unique paired participant roster")
    subjects = paired.subject_id.tolist()
    if any(Path(s).name != s or s in {"", ".", ".."} for s in subjects):
        raise ValueError("Invalid participant identifier")
    if release_mapping is not None:
        mapping = pd.read_csv(release_mapping, dtype=str)
        if not mapping.subject_id.is_unique or not set(subjects).issubset(mapping.subject_id):
            raise ValueError("Release mapping must contain each paired participant exactly once")
        if "release" in paired and "release" in mapping:
            expected = paired.set_index("subject_id").release.astype(str)
            actual = mapping.set_index("subject_id").loc[expected.index, "release"]
            if not actual.equals(expected):
                raise ValueError("Release mapping differs from paired metadata")
        subjects = [s for s in mapping.subject_id if s in set(subjects)]
    requested = set(participants or [])
    if participants_file is not None:
        if participants_file.suffix == ".csv":
            table = pd.read_csv(participants_file, dtype=str)
            column = "subject_id" if "subject_id" in table else "participant_id"
            requested.update(table[column].dropna())
        else:
            requested.update(line.strip() for line in participants_file.read_text().splitlines()
                             if line.strip())
    if participants is not None or participants_file is not None:
        if not requested or not requested.issubset(subjects):
            raise ValueError("Participant selection is empty or contains ineligible participants")
        subjects = [s for s in subjects if s in requested]
    windows = manifest.loc[
        manifest.subject_id.isin(subjects)
        & manifest.final_analysis_action.eq("ACCEPT")
        & manifest.participant_paired_eligible.eq("YES")
        & manifest.condition.isin(CONDITIONS)
    ].copy()
    if windows.window_id.isna().any() or not windows.window_id.is_unique:
        raise ValueError("Missing or duplicate accepted window IDs")
    for column in ("start_sample_inclusive", "stop_sample_exclusive", "sfreq_hz"):
        values = pd.to_numeric(windows[column], errors="raise")
        if not np.isfinite(values).all() or not (values == values.astype(int)).all():
            raise ValueError(f"Invalid integer coordinates: {column}")
        windows[column] = values.astype(int)
    if not (windows.sfreq_hz.eq(100).all()
            and windows.start_sample_inclusive.ge(0).all()
            and (windows.stop_sample_exclusive - windows.start_sample_inclusive).eq(400).all()):
        raise ValueError("Expected complete four-second windows at 100 Hz")
    if not windows.positive_bad_overlap_sec.eq(0).all():
        raise ValueError("Accepted manifest contains BAD overlap")
    counts = windows.groupby(["subject_id", "condition"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=subjects, columns=list(CONDITIONS), fill_value=0)
    if not counts.ge(5).all().all():
        raise ValueError("Insufficient accepted windows")
    for condition in CONDITIONS:
        expected = paired.set_index("subject_id").loc[subjects, f"{condition}_accepted_window_count"]
        if not np.array_equal(counts[condition], expected):
            raise ValueError("Accepted window counts differ from paired roster")
    groups = dict(tuple(windows.groupby(["subject_id", "condition"], sort=False)))
    for group in groups.values():
        ordered = group.sort_values("start_sample_inclusive")
        if np.any(ordered.start_sample_inclusive.to_numpy()[1:] < ordered.stop_sample_exclusive.to_numpy()[:-1]):
            raise ValueError("Overlapping accepted windows")
    return subjects, groups


def iter_accepted_windows(subject, condition, selected):
    selected = selected.sort_values("start_sample_inclusive")

    fif_path = RECORDS_DIR / subject / f"{condition}_final_raw.fif"
    selector = SegmentAwareEpochSelector.from_fif(fif_path, condition)

    try:
        raw = selector.raw
        picks = mne.pick_types(raw.info, eeg=True, exclude=[])

        assert selector.sfreq == 100
        assert raw.first_samp == 0
        assert [raw.ch_names[i] for i in picks] == [
            f"E{i}" for i in range(1, 129)
        ]

        # Divide recording at Rest joins and BAD intervals
        boundaries = {0, selector.n_times}
        boundaries.update(selector.rest_joins)

        for _, bad_start, bad_stop in selector.positive_bad_intervals:
            boundaries.update((bad_start, bad_stop))

        boundaries = sorted(boundaries)

        # Cache the most recently resampled valid segment
        cached_segment = None
        cached_data = None

        for row in selected.itertuples(index=False):

            start = int(row.start_sample_inclusive)
            stop = int(row.stop_sample_exclusive)

            assert stop - start == 400

            # Original scientific acceptance check
            decision = selector.decide(start, stop)
            if not decision.accepted:
                raise RuntimeError(
                    f"Rejected manifest window {row.window_id}: "
                    f"{decision.reason}"
                )

            # Find the valid segment containing this window
            index = bisect_right(boundaries, start) - 1
            seg_start = boundaries[index]
            seg_stop = boundaries[index + 1]

            if stop > seg_stop:
                raise RuntimeError(
                    f"Window crosses a segment boundary: {row.window_id}"
                )

            segment = (seg_start, seg_stop)

            # Resample each valid segment only once
            if segment != cached_segment:

                eeg_100 = selector.get_epoch(
                    start_sample=seg_start,
                    n_samples=seg_stop - seg_start,
                    picks=picks
                )

                cached_data = resample_valid_segment(eeg_100)
                cached_segment = segment

            # Extract the same 4-second window at 200 Hz
            offset = (start - seg_start) * 2
            eeg_200 = cached_data[:, offset:offset + 800].copy()

            assert eeg_200.shape == (128, 800)
            assert np.isfinite(eeg_200).all()

            yield row.window_id, eeg_200

    finally:
        selector.raw.close()


def resample_valid_segment(eeg_100):

    assert eeg_100.ndim == 2
    assert eeg_100.shape[0] == 128
    assert eeg_100.shape[1] >= 400
    assert np.isfinite(eeg_100).all()

    # Resample the complete valid segment: 100 Hz -> 200 Hz
    eeg_200 = resample_poly(
        eeg_100,
        up=2,
        down=1,
        axis=-1,
        padtype="reflect"
    ).astype(np.float32)

    assert eeg_200.shape == (128, eeg_100.shape[1] * 2)
    assert np.isfinite(eeg_200).all()

    return eeg_200


def load_reve_positions(subject, device):
    import torch

    positions_by_condition = []
    head_positions_by_condition = []
    bank = json.loads(POSITION_BANK.read_text())
    canonical = np.array([bank[f"E{i}"] for i in range(1, 129)], dtype=np.float64)
    if canonical.shape != (128, 3) or not np.isfinite(canonical).all():
        raise ValueError("Invalid REVE EGI electrode position bank")

    for condition in ("rest", "movie"):

        fif_path = (
            RECORDS_DIR / subject / f"{condition}_final_raw.fif"
        )

        with mne.io.read_raw_fif(
            fif_path, preload=False, verbose="ERROR"
        ) as raw:

            picks = mne.pick_types(
                raw.info, eeg=True, exclude=[]
            )

            names = [raw.ch_names[i] for i in picks]

            assert names == [
                f"E{i}" for i in range(1, 129)
            ]

            assert all(
                raw.info["chs"][i]["coord_frame"]
                == mne.io.constants.FIFF.FIFFV_COORD_HEAD
                for i in picks
            ), "Electrode coordinates are not in head coordinates"

            xyz = np.array([
                raw.info["chs"][i]["loc"][:3]
                for i in picks
            ], dtype=np.float32)

            assert xyz.shape == (128, 3)
            assert np.isfinite(xyz).all()
            assert np.all(np.linalg.norm(xyz, axis=1) > 0.02)
            assert np.all(np.linalg.norm(xyz, axis=1) < 0.25)
            head_positions_by_condition.append(xyz)

            # FIF uses MNE head coordinates; the official bank uses a different
            # origin/orientation. Require identical geometry and metre scale
            # before expressing the FIF positions in the bank's coordinates.
            source = xyz.astype(np.float64)
            centered = source - source.mean(axis=0)
            target = canonical - canonical.mean(axis=0)
            u, _, vh = np.linalg.svd(centered.T @ target)
            correction = np.eye(3)
            correction[-1, -1] = np.linalg.det(u @ vh)
            rotation = u @ correction @ vh
            converted = centered @ rotation + canonical.mean(axis=0)
            residual = float(np.abs(converted - canonical).max())
            if residual > 1e-6:
                raise RuntimeError(
                    f"{subject} {condition}: FIF geometry/scale does not match "
                    f"the pinned REVE EGI bank (rigid-fit residual {residual} m)"
                )
            print(f"{subject} {condition}: 128 aligned head->REVE positions; "
                  f"rigid-fit residual={residual:.3g} m", flush=True)
            positions_by_condition.append(converted.astype(np.float32))

    # Rest and Movie must use matching electrode coordinates
    assert np.allclose(
        head_positions_by_condition[0], head_positions_by_condition[1],
        atol=1e-6, rtol=0
    ), f"FIF head electrode mismatch: {subject}"
    assert np.allclose(
        positions_by_condition[0],
        positions_by_condition[1],
        atol=1e-6,
        rtol=0
    ), f"Electrode mismatch: {subject}"

    return torch.from_numpy(
        positions_by_condition[0]
    ).to(device)


def prepare_recording_for_reve(eeg_windows):

    # Windows are already resampled to 200 Hz
    eeg = np.stack(eeg_windows)

    assert eeg.ndim == 3
    assert eeg.shape[1:] == (128, 800)
    assert np.isfinite(eeg).all()

    # One mean and standard deviation per channel
    # across all accepted windows in this recording
    stats_data = eeg.astype(np.float64)

    mean = stats_data.mean(axis=(0, 2), keepdims=True)
    std = stats_data.std(axis=(0, 2), keepdims=True)

    if np.any(std < 1e-12):
        raise ValueError("Near-constant EEG channel detected")

    # Channel-wise Z-score and clipping
    eeg = (stats_data - mean) / std
    eeg = np.clip(eeg, -15, 15).astype(np.float32)

    assert np.isfinite(eeg).all()

    return eeg


def extract_reve_embedding(eeg_200, positions, model, device):

    import torch

    eeg_tensor = torch.from_numpy(eeg_200).to(device)
    assert eeg_tensor.shape == (128, 800)
    eeg_tensor = eeg_tensor.unsqueeze(0)
    pos_tensor = positions.unsqueeze(0).to(device)

    # Frozen REVE-Base inference
    with torch.inference_mode():
        embedding = model(eeg_tensor, pos_tensor)

    # Preserve electrodes, temporal patches, and embedding features
    assert embedding.shape == (1, 128, 4, model.config.embed_dim)
    assert torch.isfinite(embedding).all()

    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


def load_reve_model():
    import torch
    from transformers import AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("REVE-Base extraction requires a CUDA GPU")
    device = torch.device("cuda")
    torch.cuda.init()
    assert (torch.ones(1, device=device) + 1).item() == 2
    print("CUDA device:", torch.cuda.get_device_name(device), flush=True)

    model, loading_info = AutoModel.from_pretrained(
        REVE_MODEL_ID,
        revision=REVE_MODEL_REVISION,
        code_revision=REVE_MODEL_REVISION,
        trust_remote_code=True,
        use_safetensors=True,
        output_loading_info=True,
        cache_dir=CHECKPOINT_CACHE,
        local_files_only=not ALLOW_DOWNLOAD,
    )
    if any(loading_info.get(key) for key in
           ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Checkpoint did not load exactly: {loading_info}")
    revision = model.config._commit_hash
    if revision != REVE_MODEL_REVISION or model.config.model_type != "reve":
        raise RuntimeError(f"Unexpected loaded model revision or type: {revision}, {model.config.model_type}")
    embed_dim = model.config.embed_dim
    if embed_dim != EXPECTED_EMBED_DIM:
        raise RuntimeError(f"Expected {EXPECTED_EMBED_DIM} features, loaded {embed_dim}")
    model = model.to(device).eval().requires_grad_(False)
    print(
        f"Loaded {REVE_MODEL_ID}@{revision} with embed_dim={embed_dim}; "
        f"loading info={loading_info}; EEG input=(128, 800)",
        flush=True,
    )
    return model, device


def model_metadata():
    return {
        "model_id": REVE_MODEL_ID, "model_revision": REVE_MODEL_REVISION,
        "embedding_dim": EXPECTED_EMBED_DIM, "preprocessing_version": PREPROCESSING_VERSION,
        "extraction_version": EXTRACTION_VERSION, "position_convention": POSITION_CONVENTION,
        "position_bank_revision": POSITION_BANK_REVISION,
    }


def validate_saved_output(path, subject, windows, metadata):
    """Validate saved window identity, tensor dimensions and condition means."""
    with np.load(path, allow_pickle=False) as saved:
        for key, expected in {"subject_id": subject, **metadata}.items():
            if saved[key].shape != () or saved[key].item() != expected:
                raise ValueError(f"{path}: incompatible metadata {key}")
        for condition in CONDITIONS:
            expected = windows[subject, condition].sort_values("start_sample_inclusive")
            if not np.array_equal(saved[f"{condition}_window_ids"], expected.window_id.to_numpy()):
                raise ValueError(f"{path}: {condition} window IDs differ from manifest")
            embeddings = saved[f"{condition}_embeddings"]
            mean = saved[f"{condition}_mean"]
            shape = (128, 4, EXPECTED_EMBED_DIM)
            if embeddings.shape != (len(expected), *shape) or mean.shape != shape:
                raise ValueError(f"{path}: invalid embedding shape")
            if embeddings.dtype != np.float32 or mean.dtype != np.float32:
                raise ValueError(f"{path}: expected float32 embeddings")
            if not np.isfinite(embeddings).all() or not np.isfinite(mean).all():
                raise ValueError(f"{path}: nonfinite embeddings")
            np.testing.assert_allclose(mean, embeddings.mean(axis=0, dtype=np.float64),
                                       rtol=1e-5, atol=1e-6)


def process_subject(subject, windows, metadata, model, device):
    path = OUTPUT_DIR / f"{subject}.npz"
    positions = load_reve_positions(subject, device)
    results = {}
    for condition in CONDITIONS:
        extracted = list(iter_accepted_windows(subject, condition, windows[subject, condition]))
        window_ids, eeg_windows = zip(*extracted)
        prepared = prepare_recording_for_reve(eeg_windows)
        embeddings = np.stack([
            extract_reve_embedding(eeg, positions, model, device) for eeg in prepared
        ]).astype(np.float32)
        mean = embeddings.mean(axis=0, dtype=np.float64).astype(np.float32)
        results[f"{condition}_embeddings"] = embeddings
        results[f"{condition}_window_ids"] = np.asarray(window_ids, dtype=str)
        results[f"{condition}_mean"] = mean
        print(
            f"{subject} {condition}: EEG {prepared.shape[1:]}, "
            f"embeddings {embeddings.shape}, mean {mean.shape}",
            flush=True,
        )

    with tempfile.NamedTemporaryFile(
        prefix=f".{subject}.", suffix=".tmp.npz", dir=OUTPUT_DIR, delete=False
    ) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, subject_id=subject, **metadata, **results)
        handle.flush()
        os.fsync(handle.fileno())

    try:
        validate_saved_output(temporary, subject, windows, metadata)
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise FileExistsError(f"Embedding already exists: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def extract(subjects, windows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        if (OUTPUT_DIR / f"{subject}.npz").exists():
            raise FileExistsError(f"Output exists for {subject}; select only pending participants or a new directory")
        for condition in CONDITIONS:
            path = RECORDS_DIR / subject / f"{condition}_final_raw.fif"
            if not path.is_file():
                raise FileNotFoundError(path)
    model, device = load_reve_model()
    metadata = model_metadata()
    for index, subject in enumerate(subjects, 1):
        print(f"[{index}/{len(subjects)}] {subject}", flush=True)
        process_subject(subject, windows, metadata, model, device)


def build_cache(subjects, windows):
    """Build condition-level mean arrays in paired roster order."""
    if CACHE_DIR.exists():
        raise FileExistsError(f"Cache directory already exists: {CACHE_DIR}")
    metadata = model_metadata()
    info = {"subjects": subjects, "shape": [len(subjects), 128, 4, EXPECTED_EMBED_DIM],
            "dtype": "float32", "source_dir": str(OUTPUT_DIR), **metadata}
    CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cache_", dir=CACHE_DIR.parent) as folder:
        staging = Path(folder) / "cache"
        staging.mkdir()
        arrays = {}
        for condition in CONDITIONS:
            path = staging / f"{condition}_mean_{len(subjects)}.npy"
            arrays[condition] = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32, shape=tuple(info["shape"]))
            path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        for index, subject in enumerate(subjects):
            path = OUTPUT_DIR / f"{subject}.npz"
            validate_saved_output(path, subject, windows, metadata)
            with np.load(path, allow_pickle=False) as saved:
                for condition in CONDITIONS:
                    arrays[condition][index] = saved[f"{condition}_mean"]
        for condition in CONDITIONS:
            arrays.pop(condition).flush()
        if CACHE_DIR.exists():
            raise FileExistsError(CACHE_DIR)
        staging.rename(CACHE_DIR)
    print(f"Saved Rest and Movie caches: {tuple(info['shape'])} float32", flush=True)


def main():
    global MANIFEST_PATH, PAIRED_CSV, RECORDS_DIR, OUTPUT_DIR, CACHE_DIR
    global POSITION_BANK, CHECKPOINT_CACHE, ALLOW_DOWNLOAD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extract", "cache"))
    parser.add_argument("--preprocessing-dir", type=Path, default=DEFAULT_PREPROCESSING)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--paired-csv", type=Path)
    parser.add_argument("--records-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint-cache", type=Path, help="Hugging Face hub cache directory")
    parser.add_argument("--position-bank", type=Path, default=POSITION_BANK)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--release-mapping", type=Path, help="Optional participant-release CSV defining cache order")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--participant", nargs="+")
    selection.add_argument("--participants-file", type=Path)
    args = parser.parse_args()
    MANIFEST_PATH = (args.manifest or args.preprocessing_dir / "model_input_manifest.csv").resolve()
    PAIRED_CSV = (args.paired_csv or args.preprocessing_dir / "paired_eligible_participants.csv").resolve()
    RECORDS_DIR = (args.records_dir or args.preprocessing_dir / "records").resolve()
    OUTPUT_DIR, CACHE_DIR = args.output_dir.resolve(), args.cache_dir.resolve()
    POSITION_BANK = args.position_bank.resolve()
    CHECKPOINT_CACHE = args.checkpoint_cache.resolve() if args.checkpoint_cache else None
    ALLOW_DOWNLOAD = args.allow_download
    if (OUTPUT_DIR.is_relative_to(RECORDS_DIR) or CACHE_DIR.is_relative_to(RECORDS_DIR)
            or CACHE_DIR.is_relative_to(OUTPUT_DIR) or OUTPUT_DIR.is_relative_to(CACHE_DIR)):
        parser.error("EEG, embedding and cache directories must be separate")
    subjects, windows = load_cohort(args.participant, args.participants_file, args.release_mapping)
    if args.mode == "extract":
        extract(subjects, windows)
    else:
        build_cache(subjects, windows)


if __name__ == "__main__":
    main()
