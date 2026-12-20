"""Prepare compact backbone, regional spectral, and fold-local learned representations."""
import numpy as np
import pandas as pd
import torch

from common import *
from encoders import encode, load_checkpoints
from extract_spectral_features import BANDS, REGIONS



def spectral(people, windows, caches, args, out):
    groups = dict(tuple(windows.groupby(["subject_id", "condition"])))
    regions = [*REGIONS, "global"]
    regional_embeddings = {key: {region: [] for region in REGIONS} for key in CONDITIONS}
    scalp = {key: [] for key in CONDITIONS}
    target_rows, mapping_rows, coverage = [], [], []
    for i, subject in zip(people.cache_index, people.subject_id):
        path = args.spectral_dir / f"{subject}.npz"
        row = {"subject_id": subject}
        with np.load(path, allow_pickle=False) as z:
            require(z["subject_id"].item() == subject, "Spectral subject identity")
            if "release" in z:
                require(z["release"].item() == groups[subject, "rest"].release.iloc[0], "Spectral release identity")
            channels, labels = z["ch_names"].tolist(), z["regions"]
            require(channels == [f"E{k}" for k in range(1, 129)] and set(REGIONS) <= set(labels),
                    f"Spectral electrode mapping {subject}")
            mapping_rows.extend(zip([subject]*128, channels, labels))
            for key in CONDITIONS:
                win = groups[subject, key]
                starts = win.start_sample_inclusive.to_numpy()
                old = z[f"{key}_starts"]
                index = pd.Index(old).get_indexer(starts)
                if np.any(index < 0):
                    raise ValueError(f"{subject} {key}: missing verified spectral windows")
                require(len(np.unique(old)) == len(old), "Duplicate spectral starts")
                np.testing.assert_array_equal(z[f"{key}_window_ids"][index], win.window_id.to_numpy())
                bp, rel = (z[f"{key}_{x}"][index].astype(float) for x in ("bp", "rel"))
                require(bp.shape == rel.shape == (len(starts),128,len(BANDS)) and np.isfinite(bp).all() and (bp > 0).all()
                        and np.isfinite(rel).all() and np.allclose(rel.sum(2), 1, atol=2e-5),
                        "Invalid stored band power")
                coverage.append(dict(subject_id=subject, condition=key, matched=len(starts),
                                     spectral_only=len(old)-len(starts), embedding_only=0, source=str(path)))
                scalp[key].append(np.stack((np.log10(bp).mean(0), rel.mean(0)), axis=-1))
                for region in regions:
                    mask = slice(None) if region == "global" else labels == region
                    absolute = np.log10(bp[:, mask].mean(1)).mean(0)
                    relative = rel[:, mask].mean((0, 1))
                    for band, a, r in zip(BANDS, absolute, relative):
                        row[f"{key}:{region}:abs:{band}"] = a
                        row[f"{key}:{region}:rel:{band}"] = r
                    if region != "global":
                        regional_embeddings[key][region].append(caches[key][i, mask].mean(0).ravel())
        for region in regions:
            for kind in ("abs", "rel"):
                for band in BANDS:
                    suffix = f":{region}:{kind}:{band}"
                    row["change" + suffix] = row["movie" + suffix] - row["rest" + suffix]
        target_rows.append(row)
    pd.DataFrame(target_rows).to_csv(out / "spectral_targets.csv.gz", index=False)
    pd.DataFrame(coverage).to_csv(out / "spectral_window_alignment.csv.gz", index=False)
    pd.DataFrame(mapping_rows, columns=["subject_id", "electrode", "region"]).to_csv(out / "regional_mapping.csv.gz", index=False)
    np.savez(out / "regional_representations.npz", **{
        f"{condition}_{region}": np.stack(values) for condition, groups in regional_embeddings.items()
        for region, values in groups.items()})
    np.savez(out / "electrode_spectra.npz", **{k: np.stack(v) for k, v in scalp.items()})
    save_json(out / "spectral_feature_manifest.json", {
        "bands_hz_left_closed_right_open": BANDS, "regions": regions, "spectral_directory": str(args.spectral_dir),
        "window_geometry": "400 samples at 100 Hz; average-referenced; accepted final FIF",
        "psd": "Welch Hann, 200-sample segments, 100-sample overlap, constant detrend; bin sum times 0.5 Hz",
        "absolute": "Mean over windows of log10(channel-mean V²); Movie minus Rest is a log10 ratio; multiply by 10 for dB",
        "relative": "Mean over windows and channels of per-channel fraction of [1,30) Hz; multiply differences by 100 for percentage points",
        "n": len(people)
    })


def run(args, out):
    people, windows, caches = read_inputs(args)
    people.to_csv(out / "participants.csv", index=False)
    windows.to_csv(out / "accepted_windows.csv.gz", index=False)
    matrix = views(*(np.stack([caches[key][i].mean(0).ravel() for i in people.cache_index]) for key in CONDITIONS))
    require(all(np.isfinite(x).all() for x in matrix.values()), "Nonfinite backbone")
    np.savez(out / "backbone.npz", **matrix)
    spectral(people, windows, caches, args, out)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    states = load_checkpoints(args, people, caches)
    learned = {}
    for (feature, release), state in states.items():
        names = VIEWS if feature == "rest_change" else (feature,)
        encoder = "common" if feature == "rest_change" else f"model_{feature}"
        chunks = {name: [] for name in names}
        for start in range(0, len(people), 12):
            ids = people.cache_index.to_numpy()[start:start+12]
            values = encode(state, caches["rest"][ids], caches["movie"][ids], feature)
            for name in names:
                chunks[name].append(values[name])
        for name, data in chunks.items():
            learned[f"{encoder}__{release}__{name}"] = np.concatenate(data)
    require(all(np.isfinite(x).all() for x in learned.values()), "Nonfinite learned representation")
    np.savez(out / "learned.npz", **learned)
    if args.split_dir:
        from split import construct
        construct(args, people, windows, caches, states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, help="Also construct C2 split-half inputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    run(args, args.output_dir)
