"""C4 geometry, held-out reconstruction, and release subspace reproducibility."""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import *
from geometry import group_learned, overlap, pca, raw_basis, reconstruction, scores


def run(args, out, experiment):
    prep = args.prepared_dir
    people = load_people(prep)
    ids = people[["subject_id", "release"]].copy()
    roster = {}
    for release in RELEASES:
        train, test = split_indices(people, release)
        roster[release] = dict(train=ids.subject_id.iloc[train].tolist(), heldout=ids.subject_id.iloc[test].tolist())
    save_json(out / "fold_manifest.json", roster)
    ranklist = RANKS
    summary, dimensions, variance, held, subspaces = [], [], [], [], []
    feature_stats, bundle, descriptive = {}, {}, {}
    with np.load(prep / "backbone.npz") as base, np.load(prep / "learned.npz") as learned:
        r, m = base["rest"], base["movie"]
        distance = np.linalg.norm(m-r, axis=1)
        denom = np.sqrt((np.square(r).sum(1)+np.square(m).sum(1))/2)
        geometry = ids.assign(cosine=cosine(r, m), euclidean=distance, norm_normalized_distance=distance/denom)
        geometry.to_csv(out / "rest_movie_similarity.csv", index=False)
        geometry.rename(columns={"euclidean": "change_norm"}).drop(columns="cosine").to_csv(
            out / "change_magnitude.csv", index=False)
        norms = ids.assign(**{view: np.linalg.norm(base[view], axis=1) for view in VIEWS})
        norms.to_csv(out / "participant_norms.csv.gz", index=False)

        for (encoder, view), mapping in [(("backbone", v), {}) for v in VIEWS] + list(group_learned(learned).items()):
            is_base = encoder == "backbone"
            x = base[view] if is_base else None
            for scaling in ("standardized", "centered"):
                basis = {}
                iteration = (*RELEASES, "descriptive") if is_base else RELEASES
                for release in iteration:
                    is_desc = release == "descriptive"
                    if not is_base:
                        x = learned[mapping[release]]
                    train, test = (np.arange(len(people)), None) if is_desc else split_indices(people, release)
                    state = pca(x, train, scaling=scaling)
                    score = scores(x, state, rank=40)
                    tag = f"{encoder}__{view}__{scaling}__{release}"
                    bundle.update({f"{tag}__{k}": value.astype(np.float32) for k, value in state.items()})
                    bundle[f"{tag}__scores"] = score.astype(np.float32)
                    if is_desc:
                        descriptive[tag] = score
                        moved = (x-state["mean"])/state["scale"]
                        eig = np.linalg.eigvalsh(moved @ moved.T).clip(0)
                        ev = eig[::-1]/eig.sum()
                        effective = eig.sum()**2/np.square(eig).sum()
                        dimensions.append(dict(encoder=encoder, view=view, scaling=scaling, scope=release,
                                               participation_ratio=effective, n=len(train)))
                        variance.extend(dict(encoder=encoder, view=view, scaling=scaling, scope=release,
                                             component=i, fraction=value, cumulative=ev[:i].sum())
                                        for i, value in enumerate(ev, 1))
                        if scaling == "standardized":
                            feature_stats[f"{view}__mean"] = state["mean"]
                            feature_stats[f"{view}__sd"] = x.std(0)
                            for lab, group in norms.groupby("release"):
                                v = group[view]
                                summary.append(dict(encoder=encoder, view=view, release=lab,
                                                    n=len(v), n_features=x.shape[1], mean_norm=v.mean(),
                                                    sd_norm=v.std(), median_norm=v.median(),
                                                    median_cosine=geometry.loc[v.index, "cosine"].median(),
                                                    median_distance=geometry.loc[v.index, "euclidean"].median(),
                                                    median_normalized_distance=geometry.loc[v.index, "norm_normalized_distance"].median()))
                        continue
                    variance.extend(dict(encoder=encoder, view=view, scaling=scaling, scope=release, component=i,
                                         fraction=value, cumulative=state["fraction"][:i].sum())
                                    for i, value in enumerate(state["fraction"], 1))
                    for rank in ranklist:
                        if rank > len(state["components"]):
                            continue
                        mse, captured = reconstruction(x[test], state, rank)
                        require(np.isfinite(mse) and 0 <= captured <= 1+1e-8, "Reconstruction metric range")
                        held.append(dict(encoder=encoder, view=view, scaling=scaling, release=release, rank=rank,
                                         n_train=len(train), n_heldout=len(test), reconstruction_mse=mse,
                                         heldout_fraction=captured, training_fraction=state["fraction"][:rank].sum()))
                        if is_base:
                            basis.setdefault(rank, {})[release] = raw_basis(state, rank)
                for rank, groups in basis.items():
                    for first, second in itertools.combinations(groups, 2):
                        angles, agreement = overlap(groups[first], groups[second])
                        subspaces.extend(dict(view=view, scaling=scaling, rank=rank, release_a=first, release_b=second,
                                              overlap=agreement, component=i, angle_degrees=value,
                                              comparison="overlapping_training") for i, value in enumerate(angles, 1))
                if is_base:
                    # Independent, disjoint release groups provide a separate stability check.
                    first, second = (np.flatnonzero(people.release.isin(groups)) for groups in (RELEASES[::2], RELEASES[1::2]))
                    a, b = (pca(x, g, scaling=scaling) for g in (first, second))
                    for rank in ranklist:
                        if rank <= min(len(a["components"]), len(b["components"])):
                            angles, agreement = overlap(raw_basis(a, rank), raw_basis(b, rank))
                            subspaces.extend(dict(view=view, scaling=scaling, rank=rank, release_a="odd", release_b="even",
                                                  overlap=agreement, component=i, angle_degrees=value,
                                                  comparison="disjoint_release_groups") for i, value in enumerate(angles, 1))
    var, sub = pd.DataFrame(variance), pd.DataFrame(subspaces)
    for name, table in (("representation_summary", pd.DataFrame(summary)), ("explained_variance", var),
                        ("effective_dimensionality", pd.DataFrame(dimensions)), ("heldout_reconstruction_metrics", pd.DataFrame(held)),
                        ("subspace_reproducibility", sub)):
        table.to_csv(out / f"{name}.csv", index=False)
    np.savez(out / "pca_artifacts.npz", **bundle)
    np.savez(out / "feature_statistics.npz", **feature_stats)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for view in VIEWS:
        data = var.query("encoder == 'backbone' and scope == 'descriptive' and scaling == 'standardized' and component <= 40 and view == @view")
        for axis, col in zip(ax, ("fraction", "cumulative")):
            axis.plot(data.component, data[col], label=view, color=PALETTE[view])
    ax[0].set(xlabel="Principal component", ylabel="Explained variance fraction")
    ax[1].set(xlabel="Principal component", ylabel="Cumulative explained variance")
    ax[1].legend(frameon=False, fontsize=8)
    figures(out, "pca_explained_variance", fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for axis, key, label in zip(ax, ("cosine", "norm_normalized_distance"), ("Rest–Movie cosine", "Normalized Rest–Movie distance")):
        axis.hist(geometry[key], bins=30, color="#32836e")
        axis.set(xlabel=label, ylabel="Participants")
    figures(out, "rest_movie_geometry", fig)
    data = sub.query("rank == 10 and scaling == 'standardized' and component == 1")
    fig, ax = plt.subplots(figsize=(8, 4))
    overlap_groups = [data.query("view == @view and comparison == 'overlapping_training'").overlap for view in VIEWS]
    ax.boxplot(overlap_groups, tick_labels=VIEWS)
    for index, view in enumerate(VIEWS, 1):
        ax.scatter(index, data.query("view == @view and comparison == 'disjoint_release_groups'").overlap,
                   color=PALETTE[view], marker="D", zorder=3)
    ax.set(ylabel="Mean squared cosine of principal angles", xlabel="Representation")
    figures(out, "pca_subspace_reproducibility", fig)
    report(out, "C4 PCA structure and cross-release reproducibility", [
        "PCA scales and axes are fitted inside each training fold. Reconstruction uses test deviations from the training mean "
        "as the denominator. The full-cohort spectrum and participation ratio are descriptive.",
        "Subspaces are reconstructed in original feature units, orthonormalized, and compared by principal angles. "
        "Diamonds show separately fitted odd- and even-release groups. The boxplots compare overlapping LORO training folds.",
        "Learned feature axes are evaluated within each trained encoder fold. Comparisons across learned encoders use scalar reconstruction summaries."
    ])
    return dict(n=len(people), folds=len(roster), heldout_metric_rows=len(held), subspace_rows=len(subspaces))

if __name__ == "__main__":
    experiment_cli("c4", run)
