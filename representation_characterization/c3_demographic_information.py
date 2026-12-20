"""C3 age and recorded-Gender decoding and descriptive associations."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from common import *
from geometry import group_learned
from probes import PROTOCOL, bh, paired, partial, probe


def age_metrics(y, p, baseline):
    e = y-p
    return dict(n=len(y), r2=1-np.square(e).mean()/y.var(), mae=np.abs(e).mean(),
                rmse=np.sqrt(np.square(e).mean()), pearson=np.corrcoef(y, p)[0, 1],
                baseline_r2=1-np.square(y-baseline).mean()/y.var(), baseline_mae=np.abs(y-baseline).mean(),
                baseline_rmse=np.sqrt(np.square(y-baseline).mean()))


def gender_metrics(y, p, baseline):
    predicted = p >= .5
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    bd = baseline >= .5
    return dict(n=len(y), roc_auc=roc_auc_score(y, p) if both else np.nan,
                balanced_accuracy=balanced_accuracy_score(y, predicted) if both else np.nan,
                accuracy=accuracy_score(y, predicted), macro_f1=f1_score(y, predicted, labels=[0,1], average="macro", zero_division=0),
                sensitivity_F=tn/(tn+fp) if tn+fp else np.nan, sensitivity_M=tp/(tp+fn) if tp+fn else np.nan,
                true_F_pred_F=tn, true_F_pred_M=fp, true_M_pred_F=fn, true_M_pred_M=tp,
                baseline_accuracy=accuracy_score(y, bd),
                baseline_balanced_accuracy=balanced_accuracy_score(y, bd) if both else np.nan,
                baseline_roc_auc=roc_auc_score(y, baseline) if both else np.nan)


def association_table(y, columns, people, adjust=True, encoder="backbone", scope="descriptive"):
    """HC3 coefficient intervals and exact nested F tests for the joint demographic block."""
    y = np.asarray(y, dtype=float).reshape(len(people), -1)
    age_gender = people[["age", "gender"]].to_numpy()
    nuisance = pd.get_dummies(people.release, drop_first=True, dtype=float).to_numpy() if adjust else np.empty((len(y), 0))
    if adjust:
        nuisance = np.column_stack((nuisance, people[QUALITY]))
    a = np.column_stack((np.ones(len(y)), nuisance, age_gender))
    inv = np.linalg.pinv(a)
    beta = inv @ y
    residual = y - a @ beta
    leverage = np.sum(a*inv.T, axis=1).clip(max=1-1e-8)
    squared = np.square(residual/(1-leverage[:, None]))
    se = np.sqrt(np.square(inv[-2:]) @ squared)
    df = len(y)-np.linalg.matrix_rank(a)
    critical = stats.t.ppf(0.975, df)
    raw, adj, p, ci = partial(age_gender, y, nuisance)
    rows = []
    for i, family in enumerate(("age", "recorded_Gender")):
        effect, error = beta[-2+i], se[i]
        rows.append(pd.DataFrame(dict(encoder=encoder, scope=scope, target=columns, family=family,
                                      adjustment="quality_release" if adjust else "demographics",
                                      n=len(y), effect=effect, ci_low=effect-critical*error, ci_high=effect+critical*error,
                                      p=2*stats.t.sf(np.abs(effect/error), df))))
    rows.append(pd.DataFrame(dict(encoder=encoder, scope=scope, target=columns, family="joint_demographic",
                                  adjustment="quality_release" if adjust else "demographics", n=len(y), effect=raw,
                                  adjusted_partial_r2=adj, ci_low=ci[:, 0], ci_high=ci[:, 1], p=p)))
    return pd.concat(rows, ignore_index=True)


def run(args, out, experiment):
    pdir = args.prepared_dir
    geom = args.geometry_dir
    people = load_people(pdir)
    check_folds(geom, people)
    labels = people.release.to_numpy()
    age, gender = people.age.to_numpy(), people.gender.to_numpy()
    plain = np.empty((len(people), 0))
    age_outputs, gender_outputs, per_release, configurations = [], [], [], {}
    age_predictions, gender_predictions = [], []
    associations = []
    with np.load(pdir / "backbone.npz") as base, np.load(pdir / "learned.npz") as learned, np.load(geom / "pca_artifacts.npz") as pca_file:
        group = group_learned(learned)
        specs = [(("backbone", v), {}) for v in VIEWS] + list(group.items())
        known = pd.read_csv(geom / "rest_movie_similarity.csv").set_index("subject_id").loc[people.subject_id]
        norms = pd.read_csv(geom / "participant_norms.csv.gz").set_index("subject_id").loc[people.subject_id]
        named = {f"{view}_norm": norms[view].to_numpy() for view in VIEWS}
        named.update({k: known[k].to_numpy() for k in ("cosine", "euclidean", "norm_normalized_distance")})
        heldout_norms = {}
        for (encoder, view), mapping in specs:
            raw = base[view] if encoder == "backbone" else None
            outer = {r: pca_file[f"{encoder}__{view}__standardized__{r}__scores"] for r in RELEASES}
            if raw is not None:
                descriptive = pca_file[f"backbone__{view}__standardized__descriptive__scores"]
                for j, col in enumerate(descriptive[:, :10].T, 1):
                    named[f"{view}_PC{j}"] = col
            else:
                norm = np.zeros(len(people))
                for r, key in mapping.items():
                    idx = people.release.eq(r).to_numpy()
                    norm[idx] = np.linalg.norm(learned[key][idx], axis=1)
                heldout_norms.setdefault(encoder, {})[f"{view}_norm"] = norm
            inner = {}
            for task, y, nuisance in (("age", age, plain), ("gender", gender, plain),
                                      ("gender_age_adjusted", gender, age[:, None])):
                binary = task != "age"
                predict, baseline, cfg = probe(y, labels, nuisance, raw, outer, binary=binary, inner_cache=inner)
                configs_key = f"{encoder}__{view}__{task}"
                configurations[configs_key] = cfg
                p, b = predict[:, 0], baseline[:, 0]
                meta = dict(encoder=encoder, view=view, task=task)
                predictions = people[["subject_id", "release"]].assign(**meta, actual=y, prediction=p, baseline=b)
                funcs = gender_metrics if binary else age_metrics
                result = dict(**meta, **funcs(y, p, b))
                if binary:
                    rng = np.random.default_rng(SEED)
                    groups = [np.flatnonzero(labels == release) for release in RELEASES]
                    pick = rng.integers(len(groups), size=(DRAWS, len(groups)))
                    sizes = np.array([len(g) for g in groups])
                    win = (p >= .5) == y
                    ref = (b >= .5) == y
                    counts = np.array([win[g].sum()-ref[g].sum() for g in groups])
                    ci = np.quantile(counts[pick].sum(1)/sizes[pick].sum(1), [.025, .975])
                    result.update(delta_accuracy=win.mean()-ref.mean(), delta_accuracy_low=ci[0], delta_accuracy_high=ci[1])
                    gender_outputs.append(result)
                    gender_predictions.append(predictions)
                else:
                    comparison = paired(y, predict, baseline, labels)
                    result.update({k: v[0] for k, v in comparison.items()})
                    age_outputs.append(result)
                    age_predictions.append(predictions)
                for release in RELEASES:
                    at = labels == release
                    per_release.append(dict(**meta, release=release, **funcs(y[at], p[at], b[at])))
        for encoder, mapping in [("backbone", named), *heldout_norms.items()]:
            for adjust in (False, True):
                associations.append(association_table(np.column_stack(list(mapping.values())), list(mapping), people,
                                                       adjust=adjust, encoder=encoder,
                                                       scope="descriptive" if encoder == "backbone" else "heldout_scalar_norms"))
    age_table = bh(pd.DataFrame(age_outputs), ["encoder"], p="paired_p")
    gender_table = pd.DataFrame(gender_outputs)
    assoc = bh(pd.concat(associations, ignore_index=True), ["encoder", "adjustment", "family"])
    age_table.to_csv(out / "age_probe_metrics.csv", index=False)
    gender_table.to_csv(out / "gender_probe_metrics.csv", index=False)
    age_frame = pd.concat(age_predictions, ignore_index=True)
    age_frame.to_csv(out / "age_probe_predictions.csv.gz", index=False)
    contrasts = []
    for encoder in ("backbone", "common"):
        group = age_frame[age_frame.encoder.eq(encoder)]
        if group.empty:
            continue
        values = group.pivot(index="subject_id", columns="view", values="prediction").loc[people.subject_id]
        effects = paired(age, values[["rest"]].to_numpy(), values[["movie"]].to_numpy(), labels)
        contrasts.append(dict(encoder=encoder, first="rest", second="movie", n=len(people),
                              **{k: v[0] for k, v in effects.items()}))
    bh(pd.DataFrame(contrasts), ["encoder"], p="paired_p").to_csv(out / "planned_age_contrasts.csv", index=False)
    pd.concat(gender_predictions, ignore_index=True).to_csv(out / "gender_probe_predictions.csv.gz", index=False)
    pd.DataFrame(per_release).to_csv(out / "per_release_metrics.csv", index=False)
    assoc[assoc.adjustment.eq("demographics")].to_csv(out / "demographic_associations.csv", index=False)
    assoc[assoc.adjustment.eq("quality_release")].to_csv(out / "adjusted_associations.csv", index=False)
    assoc.groupby(["encoder", "adjustment", "family"]).size().rename("tests").reset_index().to_csv(out / "multiplicity_families.csv", index=False)
    save_json(out / "probe_configurations.json", {"policy": PROTOCOL, "fold_penalties": configurations})
    fig, axes = plt.subplots(1, len(VIEWS), figsize=(15, 3.4), sharex=True, sharey=True)
    for ax, view in zip(axes, VIEWS):
        d = next(x for x in age_predictions if x.encoder.iloc[0] == "backbone" and x.view.iloc[0] == view)
        ax.scatter(d.actual, d.prediction, s=7, alpha=.4, color=PALETTE[view], rasterized=True)
        bounds = [float(age.min()), float(age.max())]
        ax.plot(bounds, bounds, color="#777777", linewidth=.75)
        ax.set(title=view, xlabel="Age (years)")
    axes[0].set_ylabel("Predicted age (years)")
    figures(out, "age_prediction", fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, (label, group) in enumerate(gender_table.groupby(["encoder", "task"])):
        if label[0] not in ("backbone", "common"):
            continue
        block = group.set_index("view").loc[list(VIEWS)]
        ax.scatter(np.arange(len(VIEWS))+(j-1.5)*.12, block.roc_auc, label=" / ".join(label), s=22)
    ax.axhline(.5, color="#777777", linewidth=.75)
    ax.set(xticks=np.arange(len(VIEWS)), xticklabels=VIEWS, ylabel="Out-of-release ROC-AUC")
    ax.legend(frameon=False, fontsize=8)
    figures(out, "recorded_gender_prediction", fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    table = assoc.query("encoder == 'backbone' and adjustment == 'quality_release' and family == 'joint_demographic'")
    heat = np.stack([table.set_index("target").loc[[f"{v}_PC{i}" for i in range(1,11)], "effect"] for v in VIEWS])
    image = ax.imshow(heat, aspect="auto", cmap="viridis", vmin=0)
    ax.set(yticks=np.arange(len(VIEWS)), yticklabels=VIEWS, xticks=np.arange(10), xticklabels=np.arange(1, 11),
           xlabel="Descriptive principal component")
    fig.colorbar(image, label="Joint demographic partial R²")
    figures(out, "demographic_association_heatmap", fig)
    best = age_table.query("encoder == 'backbone'").sort_values("r2").iloc[-1]
    auc = gender_table.query("encoder == 'backbone' and task == 'gender'").roc_auc
    report(out, "C3 Demographic information", [
        f"The best backbone age probe was {best['view']} with pooled R² {best.r2:.3f} and MAE {best.mae:.2f} years. "
        f"Backbone ROC-AUC for the recorded F/M category ranged from {auc.min():.3f} to {auc.max():.3f}.",
        "Chronological age probes use EEG features only. The primary recorded-Gender probe uses EEG only and is compared with "
        "outer training prevalence. The age-adjusted comparison uses an age-only baseline. The BIDS dictionary labels the field "
        "Gender. Ascertainment is unspecified.",
        "Common and independent supervised encoders have distinct fitting histories. Demographic recovery concerns information "
        "in the representation and does not establish a causal explanation for internalizing prediction."
    ])
    return dict(n=len(people), age_probes=len(age_table), gender_probes=len(gender_table), association_tests=len(assoc))

if __name__ == "__main__":
    experiment_cli("c3", run)
