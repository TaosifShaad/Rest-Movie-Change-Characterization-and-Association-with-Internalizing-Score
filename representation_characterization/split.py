"""Construct raw-sample disjoint halves from the retained frozen window archives."""
import hashlib
import multiprocessing
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from common import *
from encoders import encode

VARIANTS = tuple([f"split_{i:02d}" for i in range(10)] + ["matched", "temporal"])


def greedy(g):
    """Earliest finish is maximum cardinality for the single-record, equal-duration intervals."""
    end = -1
    chosen = []
    for k, row in enumerate(g.itertuples()):
        if row.start_sample_inclusive >= end:
            chosen.append(k)
            end = row.stop_sample_exclusive
    return np.asarray(chosen, dtype=int)


def split_plan(selected, number, rng, temporal=False):
    if len(selected) > number:
        # Midpoints of equal strata retain coverage of the whole recording.
        selected = selected[((np.arange(number)+0.5)*len(selected)/number).astype(int)]
    if temporal:
        return selected.reshape(2, -1)
    pairs = selected.reshape(-1, 2).copy()
    flip = rng.integers(2, size=len(pairs)).astype(bool)
    pairs[flip] = pairs[flip, ::-1]
    return pairs.T


def plans(group, selected, matched, subject, condition):
    stable = int.from_bytes(hashlib.sha256(f"{subject}/{condition}".encode()).digest()[:8], "little")
    counts = len(selected)//2*2
    for i, variant in enumerate(VARIANTS):
        rng = np.random.default_rng([SEED, stable, i])
        halves = split_plan(selected, matched if variant == "matched" else counts, rng, variant == "temporal")
        a, b = halves
        start = group.start_sample_inclusive.to_numpy()
        stop = group.stop_sample_exclusive.to_numpy()
        require(not np.any((start[a, None] < stop[b]) & (stop[a, None] > start[b])) and len(a) == len(b) >= 2,
                "Raw-sample overlap or invalid split size")
        yield variant, halves


def construct(args, people, windows, caches, states):
    out = args.split_dir
    require(args.window_archives is not None, "C2 requires window archives")
    out.mkdir(parents=True, exist_ok=False)
    full = people
    index = np.arange(len(full))
    groups = dict(tuple(windows.groupby(["subject_id", "condition"])))
    eligible, assignment, retained, replay = [], [], [], []
    compact, learned, predicted = {}, {}, {}
    started = time.monotonic()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    for i in index:
        row = full.iloc[i]
        s, release = row.subject_id, row.release
        g = {cond: groups[s, cond].reset_index(drop=True) for cond in CONDITIONS}
        selected = {cond: greedy(g[cond]) for cond in CONDITIONS}
        matched = min(len(value)//2*2 for value in selected.values())
        eligible.append(dict(subject_id=s, release=release, eligible=matched >= 4, matched_total_per_condition=matched,
                             **{f"{cond}_accepted": len(g[cond]) for cond in CONDITIONS},
                             **{f"{cond}_nonoverlap": len(selected[cond]) for cond in CONDITIONS}))
        if matched < 4:
            continue
        path = args.window_archives / f"{s}.npz"
        tensors = {}
        with np.load(path, allow_pickle=False) as z:
            for name, expected in {"subject_id": s, "model_id": MODEL, "model_revision": REVISION}.items():
                require(z[name].item() == expected, f"Window archive provenance {s} {name}")
            for cond in CONDITIONS:
                group = g[cond]
                np.testing.assert_array_equal(z[f"{cond}_window_ids"], group.window_id)
                x = z[f"{cond}_embeddings"]
                require(x.shape == (len(group), 128, 4, 512) and x.dtype == np.float32
                        and np.isfinite(x).all(), "Invalid individual window data")
                mean = x.mean(0, dtype=np.float64)
                np.testing.assert_allclose(mean, caches[cond][int(row.cache_index)], rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(z[f"{cond}_mean"], caches[cond][int(row.cache_index)])
                replay.append(dict(subject_id=s, condition=cond, windows=len(x),
                                   max_abs_difference=float(np.abs(mean-caches[cond][int(row.cache_index)]).max())))
                tensors[cond] = {}
                for variant, halves in plans(group, selected[cond], matched, s, cond):
                    means = []
                    for h, half in enumerate(halves):
                        rows = group.iloc[half]
                        assignment.extend(zip([s]*len(half), [release]*len(half), [variant]*len(half),
                                              [cond]*len(half), [h]*len(half),
                                              rows.window_id, rows.start_sample_inclusive, rows.stop_sample_exclusive))
                        means.append(x[half].mean(0, dtype=np.float64).astype(np.float32))
                    tensors[cond][variant] = means
        retained.append(i)
        for variant in VARIANTS:
            rest, movie = [np.stack(tensors[cond][variant]) for cond in CONDITIONS]
            compact.setdefault(variant, []).append(np.stack((rest.mean(1).reshape(2, -1), movie.mean(1).reshape(2, -1)), axis=1))
            for (feature, fold), state in states.items():
                if fold != release:
                    continue
                values = encode(state, rest, movie, feature)
                with torch.inference_mode():
                    prediction = state[0].head(torch.from_numpy(values[feature])).squeeze(-1).numpy()
                predicted.setdefault((variant, feature), []).append(prediction)
                names = VIEWS if feature == "rest_change" else (feature,)
                encoder = "common" if feature == "rest_change" else f"model_{feature}"
                for name in names:
                    learned.setdefault(f"{variant}__{encoder}__{name}", []).append(values[name])
        if len(retained) % 50 == 0:
            print(f"Verified and split {len(retained)} participants in {time.monotonic()-started:.1f} s", flush=True)
    require(len(retained) > 0, "No eligible split-half participants")
    selected = full.iloc[retained].copy()
    selected.to_csv(out / "participants.csv", index=False)
    pd.DataFrame(eligible).to_csv(out / "split_eligibility.csv", index=False)
    pd.DataFrame(assignment, columns=["subject_id", "release", "variant", "condition", "half", "window_id",
                                      "start_sample", "stop_sample"]).to_csv(out / "split_assignments.csv.gz", index=False)
    pd.DataFrame(replay).to_csv(out / "cache_recombination.csv", index=False)
    np.savez(out / "halves.npz", **{key: np.stack(rows) for key, rows in compact.items()})
    # Held-out cohort order is common, but only within-release feature coordinates are comparable.
    np.savez(out / "learned_halves.npz", **{key: np.stack(rows) for key, rows in learned.items()})
    np.savez(out / "prediction_halves.npz", **{"__".join(key): np.stack(rows) for key, rows in predicted.items()})

    return len(retained)
