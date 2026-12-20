"""C1 matched spectral associations and out-of-release probes."""
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import *
from geometry import group_learned, pca, scores
from probes import bh, paired, partial, probe
from extract_spectral_features import BANDS, REGIONS


TARGETS = {
    "rest": ("rest",), "movie": ("movie",), "change": ("change",),
    "rest_movie": ("rest", "movie", "change"), "rest_change": ("rest", "change"),
    "rest_prechange": ("rest", "change"),
}


def association(x, y, columns, nuisance, meta, families=None):
    values, adjusted, p, ci = partial(x, y, nuisance)
    return pd.DataFrame(dict(**meta, target=list(columns), n=len(x), partial_r2=values,
                             adjusted_partial_r2=adjusted, p=p, ci_low=ci[:, 0], ci_high=ci[:, 1],
                             family=families if families is not None else meta.get("kind", "other")))


def family(name):
    condition, region, _, _ = name.split(":")
    if region != "global":
        return "regional"
    return "primary_change" if condition == "change" else "supporting_levels"


def target_subset(table, view):
    return [c for c in table.columns if c.split(":")[0] in TARGETS[view]]


def fit_probes(out, people, vars, pca_file, prep):
    labels = people.release.to_numpy()
    nuisance = people[["age", "gender", *QUALITY]].to_numpy()
    metrics, predictions, configurations, fold_rows = [], [], {}, []
    with np.load(prep / "backbone.npz") as base, np.load(prep / "learned.npz") as learned:
        structures = [(("backbone", v), {}) for v in VIEWS] + list(group_learned(learned).items())
        for (encoder, view), _ in structures:
            columns = target_subset(vars, view)
            y = vars[columns].to_numpy()
            raw = base[view] if encoder == "backbone" else None
            outer = {r: pca_file[f"{encoder}__{view}__standardized__{r}__scores"] for r in RELEASES}
            full, null, chosen = probe(y, labels, nuisance, raw, outer)
            configs = {r: {k: dict(zip(columns, vals)) for k, vals in d.items()} for r, d in chosen.items()}
            configurations[f"{encoder}__{view}"] = configs
            effects = paired(y, full, null, labels)
            row = pd.DataFrame(dict(encoder=encoder, view=view, target=columns, n=len(y),
                                    family=[family(c) for c in columns],
                                    r2=1-np.square(y-full).mean(0)/y.var(0),
                                    nuisance_r2=1-np.square(y-null).mean(0)/y.var(0),
                                    mse=np.square(y-full).mean(0), nuisance_mse=np.square(y-null).mean(0), **effects))
            metrics.append(row)
            for release in RELEASES:
                at = labels == release
                yf, pf, bf = y[at], full[at], null[at]
                v = yf.var(0)
                fold_rows.append(pd.DataFrame(dict(encoder=encoder, view=view, release=release,
                    target=columns, n=at.sum(), r2=1-np.square(yf-pf).mean(0)/v,
                    nuisance_r2=1-np.square(yf-bf).mean(0)/v,
                    mse=np.square(yf-pf).mean(0), nuisance_mse=np.square(yf-bf).mean(0))))
            predictions.append(pd.DataFrame(dict(encoder=encoder, view=view,
                subject_id=np.repeat(people.subject_id.to_numpy(), len(columns)), release=np.repeat(labels, len(columns)),
                target=np.tile(columns, len(labels)), actual=y.ravel(), predicted=full.ravel(), nuisance=null.ravel())))
    frame = bh(pd.concat(metrics, ignore_index=True), ["encoder", "family"], p="paired_p")
    frame.to_csv(out / "spectral_probe_metrics.csv", index=False)
    pd.concat(fold_rows).to_csv(out / "spectral_probe_per_release.csv", index=False)
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(out / "spectral_probe_predictions.csv.gz", index=False)
    contrasts = []
    for (encoder, target), group in predictions[predictions.target.str.startswith("change:global:")].groupby(["encoder", "target"]):
        if encoder not in ("backbone", "common"):
            continue
        actual = group[group.view.eq("rest_change")].set_index("subject_id").loc[people.subject_id, "actual"]
        values = group.pivot(index="subject_id", columns="view", values="predicted").loc[people.subject_id]
        for other in ("change", "rest_movie"):
            effects = paired(actual.to_numpy(), values[["rest_change"]].to_numpy(), values[[other]].to_numpy(), labels)
            contrasts.append(dict(encoder=encoder, first="rest_change", second=other, target=target,
                                  n=len(people), **{k: v[0] for k, v in effects.items()}))
    bh(pd.DataFrame(contrasts), ["encoder"], p="paired_p").to_csv(out / "planned_spectral_contrasts.csv", index=False)
    save_json(out / "spectral_probe_configurations.json", configurations)
    return frame


def pc_correspondence(pca_file, people, targets, adjusted):
    rows = []
    for view in VIEWS:
        columns = [c for c in target_subset(targets, view) if family(c) != "regional"]
        y = targets[columns].to_numpy()
        basis = []
        for release in RELEASES:
            tag = f"backbone__{view}__standardized__{release}"
            weights = pca_file[tag + "__components"][:10]/pca_file[tag + "__scale"]
            basis.append(weights/np.linalg.norm(weights, axis=1)[:, None])
        # Signed stability diagnostic for same-rank, positively oriented score vectors.
        pair = np.stack([(a*b).sum(1) for i, a in enumerate(basis) for b in basis[i+1:]])
        stable = np.median(pair, axis=0)
        for release in RELEASES:
            tag = f"backbone__{view}__standardized__{release}"
            state = pca_file[tag+"__scores"][:, :10]
            train, held = split_indices(people, release)
            for scope, idx in (("outer_training", train), ("outer_heldout", held)):
                if len(idx) <= 8:
                    continue
                nuisance = adjusted[idx]
                if scope == "outer_heldout":
                    nuisance = nuisance[:, :2]
                else:
                    nuisance = nuisance[:, :2]
                z = np.column_stack((np.ones(len(idx)), nuisance))
                design = np.column_stack((state[idx], y[idx]))
                res = design-z@np.linalg.lstsq(z, design, rcond=None)[0]
                p_r = np.corrcoef(res.T)[:10, 10:]
                df = len(idx)-np.linalg.matrix_rank(z)-1
                for j, r in enumerate(p_r):
                    t = r*np.sqrt(df/np.maximum(1-r*r, 1e-15))
                    low_high = np.tanh(np.arctanh(np.clip(r, -.999999999, .999999999))[None, :]
                        + np.array([-1.96, 1.96])[:, None]/np.sqrt(df-1))
                    rows.append(pd.DataFrame(dict(encoder="backbone", view=view, release=release,
                        scope=scope, pc=j+1, target=columns, n=len(idx), signed_partial_r=r, p=2*stats.t.sf(np.abs(t), df),
                        ci_low=low_high[0], ci_high=low_high[1],
                        median_signed_axis_cosine=stable[j], stable_orientation=stable[j]>=0.8, family="individual_pc")))
    return bh(pd.concat(rows, ignore_index=True), ["scope", "family"])


def spectral_influence(frame, people):
    """Influence of the already documented atypical Movie duration, using unchanged predictions."""
    atypical = people.loc[~people.movie_alignment_pass, "subject_id"]
    if atypical.empty:
        return pd.DataFrame()
    subset = frame[frame.target.str.startswith("change:global:")]
    rows = []
    for (encoder, view, target), group in subset.groupby(["encoder", "view", "target"]):
        hit = group.subject_id.isin(atypical)
        require(hit.sum() == len(atypical), "Spectral influence participant roster")
        for model, prediction in (("nuisance", "nuisance"), ("nuisance_plus_eeg", "predicted")):
            error = np.square(group.actual-group[prediction])
            within = error[~hit]
            actual = group.actual[~hit]
            rows.append(dict(encoder=encoder, view=view, target=target, model=model, n=len(group),
                 pooled_r2=1-error.mean()/group.actual.var(ddof=0),
                 r2_without_atypical_record=1-within.mean()/actual.var(ddof=0),
                 atypical_squared_error_share=float(error[hit].sum()/error.sum()),
                 n_atypical=int(hit.sum())))
    return pd.DataFrame(rows)


def run(args, out, experiment):
    prep = args.prepared_dir
    c4 = args.geometry_dir
    people = load_people(prep)
    check_folds(c4, people)
    vars = pd.read_csv(prep / "spectral_targets.csv.gz").set_index("subject_id").loc[people.subject_id]
    require(np.isfinite(vars.to_numpy()).all(), "Incomplete spectral target table")
    shutil.copyfile(prep / "spectral_feature_manifest.json", out / "spectral_feature_manifest.json")
    people[["subject_id", "release", "movie_alignment_pass", "movie_alignment_reason", "n_rest", "n_movie"]].to_csv(
        out / "cohort_alignment.csv", index=False)
    release_cov = pd.get_dummies(people.release, drop_first=True, dtype=float).to_numpy()
    adjusted = np.column_stack((people[["age", "gender", *QUALITY]], release_cov))
    designs = {"unadjusted": np.empty((len(people), 0)), "age_gender": adjusted[:, :2], "full": adjusted}
    assoc, regional, scalp_out = [], [], []
    with np.load(c4 / "pca_artifacts.npz") as pca_file, np.load(prep / "regional_representations.npz") as regions, np.load(prep / "learned.npz") as learned:
        for view in VIEWS:
            columns = target_subset(vars, view)
            y = vars[columns].to_numpy()
            for scaling, ranks in (("standardized", RANKS), ("centered", (10,))):
                for rank in ranks:
                    x = pca_file[f"backbone__{view}__{scaling}__descriptive__scores"][:, :rank]
                    if x.shape[1] < rank:
                        continue
                    for scope, nuisance in designs.items():
                        if len(people)-nuisance.shape[1] <= rank+1:
                            continue
                        if (scaling, rank) != ("standardized", 10) and scope != "full":
                            continue
                        families = [family(c) if (scaling, rank) == ("standardized", 10) else "rank_scale_sensitivity" for c in columns]
                        assoc.append(association(x, y, columns, nuisance, dict(encoder="backbone", view=view,
                            scope="descriptive", release="pooled", adjustment=scope, scaling=scaling, rank=rank), families))
        for (encoder, view), _ in group_learned(learned).items():
            columns = target_subset(vars, view)
            y = vars[columns].to_numpy()
            for release in RELEASES:
                held = np.flatnonzero(people.release.eq(release))
                x = pca_file[f"{encoder}__{view}__standardized__{release}__scores"][held, :10]
                for scope, nuisance in designs.items():
                    if len(held) <= 22:
                        continue
                    assoc.append(association(x, y[held], columns, nuisance[held], dict(encoder=encoder, view=view,
                        scope="heldout_association", release=release, adjustment=scope, scaling="standardized", rank=10),
                        [family(c) for c in columns]))
        for region in REGIONS:
            local = views(*(regions[f"{cond}_{region}"] for cond in CONDITIONS))
            columns = [c for c in vars.columns if c.startswith(f"change:{region}:")]
            for view in ("change", "rest_change"):
                x = local[view]
                geometry = pca(x, np.arange(len(x)), rank=10)
                regional.append(association(scores(x, geometry), vars[columns].to_numpy(), columns, adjusted,
                                            dict(encoder="backbone", view=view, region=region, scope="descriptive",
                                                 adjustment="full", kind="local_embedding_spectral")))
        with np.load(prep / "electrode_spectra.npz") as scalp:
            values = (scalp["movie"]-scalp["rest"]).reshape(len(people), -1)
            columns = [f"E{i}:{band}:{unit}" for i in range(1, 129) for band in BANDS for unit in ("abs", "rel")]
            for view in ("change", "rest_change"):
                x = pca_file[f"backbone__{view}__standardized__descriptive__scores"][:, :10]
                scalp_out.append(association(x, values, columns, adjusted, dict(encoder="backbone", view=view,
                                             scope="descriptive", adjustment="full", kind="electrode_spectral")))
        metrics = fit_probes(out, people, vars, pca_file, prep)
        pc = pc_correspondence(pca_file, people, vars, adjusted)
    influence = spectral_influence(pd.read_csv(out / "spectral_probe_predictions.csv.gz"), people)
    if not influence.empty:
        influence.to_csv(out / "spectral_influence_diagnostics.csv", index=False)
    table = bh(pd.concat(assoc, ignore_index=True), ["encoder", "scope", "adjustment", "family"])
    reg = bh(pd.concat(regional, ignore_index=True), ["family"])
    scalp = bh(pd.concat(scalp_out, ignore_index=True), ["family"])
    table.to_csv(out / "spectral_associations.csv", index=False)
    table.to_csv(out / "adjusted_partial_r2.csv", index=False)
    reg.to_csv(out / "regional_associations.csv", index=False)
    scalp.to_csv(out / "electrode_associations.csv.gz", index=False)
    pc.to_csv(out / "pc_spectral_associations.csv", index=False)
    reduced = pc.query("scope == 'outer_heldout' and stable_orientation").groupby(["view", "pc", "target"]).agg(
        releases=("release", "nunique"), median_signed_partial_r=("signed_partial_r", "median"),
        fraction_positive=("signed_partial_r", lambda v: (v > 0).mean())).reset_index()
    reduced.to_csv(out / "spectral_association_reproducibility.csv", index=False)
    families = []
    for name, df, keys in (("joint", table, ["encoder", "scope", "adjustment", "family"]),
                            ("probe", metrics, ["encoder", "family"]), ("regional", reg, ["family"]),
                            ("electrode", scalp, ["family"]), ("individual_pc", pc, ["scope", "family"])):
        families.append(df.groupby(keys).size().rename("tests").reset_index().assign(analysis=name))
    pd.concat(families, ignore_index=True).to_csv(out / "multiplicity_families.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    heat = metrics.query("encoder == 'backbone' and family == 'primary_change'").pivot(index="view", columns="target", values="delta_r2")
    image = ax.imshow(heat, aspect="auto", cmap="RdBu_r", vmin=-np.abs(heat).max().max(), vmax=np.abs(heat).max().max())
    ax.set(yticks=np.arange(len(heat)), yticklabels=heat.index, xticks=np.arange(heat.shape[1]),
           xticklabels=[c.replace("change:global:", "").replace(":", " ") for c in heat.columns])
    ax.tick_params(axis="x", rotation=40)
    fig.colorbar(image, label="Held-out incremental R²")
    figures(out, "spectral_association_heatmap", fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for view, ax in zip(("change", "rest_change"), axes):
        sub = reg[reg.view.eq(view)].assign(band=lambda t: t.target.str.split(":").str[-2:].str.join(" "))
        heat = sub.pivot(index="region", columns="band", values="adjusted_partial_r2")
        image = ax.imshow(heat, aspect="auto", cmap="viridis", vmin=min(0, reg.adjusted_partial_r2.min()), vmax=reg.adjusted_partial_r2.max())
        ax.set(yticks=np.arange(len(heat)), yticklabels=heat.index, xticks=np.arange(heat.shape[1]), xticklabels=heat.columns, title=view)
        ax.tick_params(axis="x", rotation=45)
    fig.colorbar(image, ax=axes.tolist(), label="Adjusted partial R²")
    figures(out, "regional_spectral_correspondence", fig)
    import mne
    subject = people.subject_id.iloc[0]
    with mne.io.read_raw_fif(Path(args.preprocessing_dir) / "records" / subject / "movie_final_raw.fif", preload=False, verbose="ERROR") as raw:
        pos = np.stack([raw.get_montage().get_positions()["ch_pos"][f"E{i}"][:2] for i in range(1, 129)])
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for view, ax in zip(("change", "rest_change"), axes):
        z = scalp.loc[scalp.view.eq(view)].set_index("target").loc[[f"E{i}:beta:abs" for i in range(1,129)]]
        im = ax.scatter(pos[:,0], pos[:,1], c=z.adjusted_partial_r2, cmap="viridis",
                        vmin=min(0, scalp.adjusted_partial_r2.min()), vmax=scalp.adjusted_partial_r2.max())
        ax.set(title=view, aspect="equal", xlabel="Head x (m)", ylabel="Head y (m)")
    fig.colorbar(im, ax=axes.tolist(), label="Adjusted partial R²")
    figures(out, "electrode_absolute_beta_change", fig)
    best = metrics.query("encoder == 'backbone' and family == 'primary_change'").sort_values("delta_r2").iloc[-1]
    report(out, "C1 Spectral interpretation", [
        "C1 quantifies associations between accepted-window spectral features and REVE-Base representations.",
        f"The largest backbone global spectral-change gain was {best.delta_r2:.3f} for {best['view']} and {best.target}, "
        f"with release-bootstrap 95% interval [{best.delta_r2_low:.3f}, {best.delta_r2_high:.3f}]. "
        "All targets and adjusted results are retained.",
        "Scalp dots are electrode-resolved spectral associations and show no anatomical source inference. "
        "Signed PC interpretation uses the largest standardized loading as the sign anchor and reports across-fold directional stability."
    ])
    return dict(n=len(people), descriptive_tests=len(table), probe_tests=len(metrics), regional_tests=len(reg), electrode_tests=len(scalp))

if __name__ == "__main__":
    experiment_cli("c1", run)
