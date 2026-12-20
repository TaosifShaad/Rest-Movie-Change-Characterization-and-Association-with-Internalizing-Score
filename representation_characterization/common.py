import json
import os
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spectral_analysis"))

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
VIEWS = ("rest", "movie", "change", "rest_movie", "rest_change")
RELEASES = []
CONDITIONS = ("rest", "movie")
MODEL = "brain-bzh/reve-base"
REVISION = "dc2a075c287bb2f6c04ee5875bd79535a0f7dba6"
SEED = 943
DRAWS = 2000
RANKS = (10, 20, 40)
QUALITY = ["n_rest", "n_movie", "rest_duration_s", "movie_duration_s",
           "n_rest_final_combined_bad_channels", "n_movie_final_combined_bad_channels"]
PALETTE = dict(zip((*VIEWS, "rest_prechange"), ("#246b9e", "#ce7731", "#8c4f91",
                                                "#32836e", "#b63f4e", "#78705d")))
def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def split_indices(people, release):
    tr = np.flatnonzero(people.release.to_numpy() != release)
    te = np.flatnonzero(people.release.to_numpy() == release)
    require(len(te) > 0 and set(people.release.iloc[tr]) == set(people.release) - {release}, "Outer split")
    return tr, te


def views(rest, movie):
    change = movie - rest
    return dict(rest=rest, movie=movie, change=change,
                rest_movie=np.concatenate((rest, movie), axis=-1),
                rest_change=np.concatenate((rest, change), axis=-1))


def cosine(a, b):
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide(np.sum(a*b, axis=-1), denom, out=np.full_like(denom, np.nan), where=denom > 0)


def figures(out, name, fig):
    fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def report(out, title, paragraphs):
    (out / "report.md").write_text("# " + title + "\n\n" + "\n\n".join(paragraphs) + "\n")


def load_people(directory):
    people = pd.read_csv(directory / "participants.csv")
    require(people.subject_id.is_unique and people.release.notna().all(), "Participant roster")
    RELEASES[:] = sorted(people.release.unique(), key=lambda r: (int(r[1:]) if r.startswith("R") and r[1:].isdigit() else float("inf"), r))
    require(len(RELEASES) >= 3, "Nested release validation requires at least three releases")
    require(all(len(people)-int(n) > 10 for n in people.release.value_counts()), "Insufficient outer training records for rank-10 PCA")
    return people


def check_folds(directory, people):
    roster = read_json(directory / "fold_manifest.json")
    for release in RELEASES:
        train, test = split_indices(people, release)
        require(roster[release] == dict(train=people.subject_id.iloc[train].tolist(),
                                       heldout=people.subject_id.iloc[test].tolist()), "PCA participant/fold alignment")


def experiment_cli(stage, run):
    parser = argparse.ArgumentParser(description=f"{stage.upper()} representation characterization")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    if stage in ("c1", "c3"):
        parser.add_argument("--geometry-dir", type=Path, help="Existing C4 geometry; otherwise compute locally")
    if stage == "c1":
        parser.add_argument("--preprocessing-dir", type=Path, required=True)
    if stage == "c2":
        parser.add_argument("--split-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if stage in ("c1", "c3") and args.geometry_dir is None:
        from c4_representational_structure import run as geometry_run
        args.geometry_dir = args.output_dir / "geometry"
        args.geometry_dir.mkdir()
        geometry_run(args, args.geometry_dir, None)
    run(args, args.output_dir, None)


def input_arguments(parser):
    for name in ("preprocessing-dir", "cache-dir", "spectral-dir", "demographics"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--window-archives", type=Path)
    parser.add_argument("--release-mapping", type=Path)
    parser.add_argument("--participants-file", type=Path, help="CSV with subject_id")
    parser.add_argument("--quality-metadata", type=Path, help="Optional CSV/TSV of exact recording bad-channel counts")
    parser.add_argument("--encoder", action="append", default=[], metavar="VIEW=CHECKPOINT_DIR")


def read_table(path):
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")


def read_inputs(args):
    paired = pd.read_csv(args.preprocessing_dir / "paired_eligible_participants.csv").set_index("subject_id", verify_integrity=True)
    caches = {}
    for condition in CONDITIONS:
        files = list(args.cache_dir.glob(f"{condition}_mean_*.json"))
        require(len(files) == 1, f"Expected one {condition} cache")
        info = read_json(files[0])
        x = np.load(files[0].with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
        ids = info["subjects"]
        require(len(set(ids)) == len(ids) and set(ids) <= set(paired.index), "Cache roster")
        require(info["model_id"] == MODEL and info["model_revision"] == REVISION
                and list(x.shape) == info["shape"] == [len(ids),128,4,512] and x.dtype == np.float32, "Cache shape/model")
        if caches:
            require(ids == people.subject_id.tolist(), "Cache condition participant alignment")
        else:
            people = paired.loc[ids].reset_index()
        caches[condition] = x
    people["cache_index"] = np.arange(len(people))
    if args.release_mapping:
        mapping = read_table(args.release_mapping).set_index("subject_id", verify_integrity=True)
        releases = mapping.loc[people.subject_id, "release"].to_numpy()
        if "release" in people:
            require(np.array_equal(releases, people.release), "Release mapping mismatch")
        people["release"] = releases
    if args.participants_file:
        requested = read_table(args.participants_file).subject_id
        require(requested.is_unique and set(requested) <= set(people.subject_id), "Participant selection")
        people = people[people.subject_id.isin(requested)].reset_index(drop=True)
    demo = read_table(args.demographics)
    if "subject_id" not in demo:
        demo = demo.rename(columns={"participant_id": "subject_id"})
    if "release" not in demo:
        demo = demo.rename(columns={"release_number": "release"})
    elif "release_number" in demo:
        require(demo.release.equals(demo.release_number), "Inconsistent demographic release fields")
    demo = demo.set_index("subject_id", verify_integrity=True).loc[people.subject_id]
    require(np.array_equal(demo.release, people.release) and demo.sex.isin(["F","M"]).all(), "Demographic alignment")
    people["age"] = demo.age.to_numpy(float)
    people["gender"] = demo.sex.eq("M").to_numpy(int)
    w = pd.read_csv(args.preprocessing_dir / "model_input_manifest.csv", low_memory=False)
    w = w[w.subject_id.isin(people.subject_id) & w.final_analysis_action.eq("ACCEPT")
          & w.participant_paired_eligible.eq("YES") & w.condition.isin(CONDITIONS)]
    w = w.sort_values(["subject_id","condition","start_sample_inclusive","window_id"])
    require(w.window_id.notna().all() and w.window_id.is_unique and w.start_sample_inclusive.ge(0).all() and w.sfreq_hz.eq(100).all()
            and (w.stop_sample_exclusive-w.start_sample_inclusive).eq(400).all()
            and w.positive_bad_overlap_sec.eq(0).all(), "Accepted window geometry")
    require(np.array_equal(w.release.to_numpy(), w.subject_id.map(people.set_index("subject_id").release).to_numpy()), "Window release alignment")
    counts = w.groupby(["subject_id","condition"]).size().unstack().loc[people.subject_id]
    recordings = pd.read_csv(args.preprocessing_dir / "recordings.csv").set_index(["subject_id","condition"], verify_integrity=True)
    for cond in CONDITIONS:
        require(np.array_equal(counts[cond], people[f"{cond}_accepted_window_count"]) and counts[cond].ge(5).all(), "Paired accepted window counts")
        people[f"n_{cond}"] = counts[cond].to_numpy()
        q = recordings.xs(cond, level="condition").loc[people.subject_id]
        require(np.array_equal(q.release, people.release) and q.sfreq_hz.eq(100).all(), "Recording metadata")
        people[f"{cond}_duration_s"] = (q.n_times/q.sfreq_hz).to_numpy()
        people[f"n_{cond}_final_combined_bad_channels"] = q.final_bad_channels.fillna("").map(lambda s: len([x for x in s.split(";") if x])).to_numpy()
    if args.quality_metadata:
        q = read_table(args.quality_metadata).rename(columns={"participant_id":"subject_id"}).set_index("subject_id", verify_integrity=True).loc[people.subject_id]
        if "release_number" in q:
            require(np.array_equal(q.release_number, people.release), "Quality metadata release mismatch")
        people[QUALITY[-2:]] = q[QUALITY[-2:]].to_numpy()
    for subject in people.subject_id:
        with np.load(args.spectral_dir / f"{subject}.npz", allow_pickle=False) as archive:
            people.loc[people.subject_id.eq(subject), "movie_alignment_pass"] = bool(archive["movie_alignment_pass"].item())
    people["movie_alignment_pass"] = people.movie_alignment_pass.astype(bool)
    people["movie_alignment_reason"] = np.where(people.movie_alignment_pass, "", "Movie stimulus timing")
    require(np.isfinite(people[["age","gender",*QUALITY]]).all().all() and people.age.gt(0).all(), "Missing covariates")
    RELEASES[:] = sorted(people.release.unique(), key=lambda r: (int(r[1:]) if r.startswith("R") and r[1:].isdigit() else float("inf"), r))
    require(len(RELEASES) >= 3, "At least three releases required")
    return people, w, caches
