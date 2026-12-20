"""C2 within-recording reproducibility with feature and participant-level evidence."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import *
from geometry import pca, scores
from split import VARIANTS
from probes import bh


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def correlations(a, b):
    if len(a) < 2:
        return np.full(a.shape[1], np.nan)
    a, b = a-a.mean(0), b-b.mean(0)
    return divide(np.sum(a*b, axis=0), np.sqrt(np.square(a).sum(0)*np.square(b).sum(0)))


def icc(a, b):
    """Two-way random-effects, single-measure, absolute agreement ICC(A,1)."""
    n = len(a)
    if n < 2:
        return np.full(a.shape[1], np.nan)
    average = (a+b)/2
    difference = a-b
    ms_person = 2*average.var(0, ddof=1)
    ms_half = n*difference.mean(0)**2/2
    ms_error = difference.var(0, ddof=1)/2
    return divide(ms_person-ms_error, ms_person+ms_error+2*(ms_half-ms_error)/n)


def units(a, b):
    a = divide(a, np.broadcast_to(np.linalg.norm(a, axis=1)[:, None], a.shape))
    b = divide(b, np.broadcast_to(np.linalg.norm(b, axis=1)[:, None], b.shape))
    ab = a@b.T
    same = np.diag(ab)
    n = len(a)
    if n < 2:
        return np.column_stack((same, np.full((n, 2), np.nan), np.full(n, np.nan)))
    between = (np.nansum(ab, axis=1)-same)/(n-1)
    return np.column_stack((same, between, same-between, ab.argmax(1) == np.arange(n)))


def resampling(labels):
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    return np.concatenate([rng.choice(g, (DRAWS, len(g))) for g in groups], axis=1)


def bootstrap_median_icc(a, b, weights):
    """Recalculate feature ICC from paired bootstrap sufficient statistics."""
    a, b = a.astype(float), b.astype(float)
    result = []
    for start in range(0, len(weights), 125):
        w = weights[start:start+125]
        n = w.sum(1)[:, None]
        am, bm = (w @ a)/n, (w @ b)/n
        va = ((w @ np.square(a))-n*np.square(am))/(n-1)
        vb = ((w @ np.square(b))-n*np.square(bm))/(n-1)
        cov = ((w @ (a*b))-n*am*bm)/(n-1)
        mp, me = (va+vb+2*cov)/2, (va+vb-2*cov)/2
        mh = n*np.square(am-bm)/2
        result.extend(np.nanmedian(divide(mp-me, mp+me+2*(mh-me)/n), axis=1))
    return np.asarray(result)


def compress_features(a, b, meta):
    values = dict(pearson=correlations(a, b), spearman=correlations(rankdata(a, axis=0), rankdata(b, axis=0)),
                  icc=icc(a, b), between_variance=((a+b)/2).var(0, ddof=1),
                  within_variance=(a-b).var(0, ddof=1)/2)
    return pd.DataFrame(dict(**meta, n=len(a), coordinate=np.arange(a.shape[1]), **values))


def run(args, out, experiment):
    inputs = args.split_dir
    people = pd.read_csv(inputs / "participants.csv")
    labels = people.release.to_numpy()
    bulk = resampling(labels)
    weights = np.stack([np.bincount(draw, minlength=len(labels)) for draw in bulk]).astype(float)
    features, norms, prediction, pcs, quality_rows, release_rows = [], [], [], [], [], []
    feature_intervals = []
    training_people = load_people(args.prepared_dir)
    with np.load(args.prepared_dir / "backbone.npz") as base:
        full_small = {view: base[view] for view in VIEWS}
    require(people.set_index("subject_id").release.equals(training_people.set_index("subject_id").loc[people.subject_id, "release"]), "Split participant alignment")
    with np.load(inputs / "halves.npz") as raw, np.load(inputs / "learned_halves.npz") as trained:
        for variant in VARIANTS:
            data = raw[variant]
            require(data.shape == (len(people), 2, 2, 2048), "Split backbone shape")
            bb = views(data[:, :, 0], data[:, :, 1])
            datasets = [("backbone", view, value) for view, value in bb.items()]
            for key in trained.files:
                current, encoder, view = key.split("__")
                if current == variant:
                    require(trained[key].shape[:2] == (len(people), 2), "Split learned shape")
                    datasets.append((encoder, view, trained[key]))
            for encoder, view, value in datasets:
                a, b = value[:, 0], value[:, 1]
                meta = dict(encoder=encoder, view=view, variant=variant)
                local = np.zeros((len(value), 5))
                local[:] = np.nan
                icc_draws = []
                fold_med = []
                for scope in (["pooled", *RELEASES] if encoder == "backbone" else RELEASES):
                    idx = np.arange(len(a)) if scope == "pooled" else np.flatnonzero(labels == scope)
                    if len(idx) < 2:
                        continue
                    aa, bb = a[idx], b[idx]
                    individual = units(aa, bb)
                    both_mean = (aa.mean(0)+bb.mean(0))/2
                    center = cosine(aa-both_mean, bb-both_mean)
                    block = np.column_stack((individual, center))
                    if (encoder == "backbone" and scope == "pooled") or encoder != "backbone":
                        local[idx] = block
                    metrics = compress_features(aa, bb, dict(**meta, release=scope))
                    if variant == VARIANTS[0] and (scope == "pooled" or encoder != "backbone"):
                        icc_draws.append(bootstrap_median_icc(aa, bb, weights[:, idx]))
                        fold_med.append(float(metrics.icc.median()))
                    if scope == "pooled" or encoder != "backbone" or variant in (VARIANTS[0], "matched"):
                        features.append(metrics)
                    release_rows.append(dict(**meta, release=scope, n=len(idx),
                                             median_feature_icc=metrics.icc.median(),
                                             median_feature_pearson=metrics.pearson.median(),
                                             median_feature_spearman=metrics.spearman.median(),
                                             mean_centered_cosine=np.nanmean(center),
                                             identification_accuracy=np.nanmean(individual[:, 3])))
                if icc_draws:
                    lo, hi = np.nanquantile(np.nanmedian(icc_draws, axis=0), [.025, .975])
                    feature_intervals.append(dict(**meta, n=len(a), estimate=float(np.nanmedian(fold_med)),
                                                  ci_low=lo, ci_high=hi, draws=DRAWS,
                                                  scope="pooled_backbone" if encoder == "backbone" else "median_of_heldout_fold_medians"))
                names = ["within_cosine", "between_cosine", "cosine_advantage", "identification", "centered_cosine"]
                for j, name in enumerate(names):
                    val = local[:, j]
                    frame = dict(**meta, metric=name, n=int(np.isfinite(val).sum()), mean=np.nanmean(val),
                                 median=np.nanmedian(val))
                    frame["ci_low"], frame["ci_high"] = np.nanquantile(np.nanmean(val[bulk], axis=1), [0.025, 0.975])
                    norms.append(frame)
                if variant == VARIANTS[0]:
                    quality_rows.append(people[["subject_id", "release"]].assign(**meta,
                         centered_cosine=local[:, -1], cosine_advantage=local[:, 2]))
                    if encoder == "backbone":
                        for release in RELEASES:
                            tr = np.flatnonzero(training_people.release.ne(release))
                            te = np.flatnonzero(labels == release)
                            if len(te) < 2:
                                continue
                            state = pca(full_small[view], tr, rank=10)
                            pcs.append(compress_features(scores(a[te], state), scores(b[te], state),
                                                         dict(**meta, release=release)))
    # Use a single outer-training PCA for both halves of each learned fold.
    with np.load(args.prepared_dir / "learned.npz") as learned, np.load(inputs / "learned_halves.npz") as halves:
        learned_pcs = []
        for key in halves.files:
            variant, encoder, view = key.split("__")
            if variant not in ("split_00", "matched"):
                continue
            x = halves[key]
            for release in RELEASES:
                idx = np.flatnonzero(labels == release)
                if len(idx) < 2:
                    continue
                train = np.flatnonzero(training_people.release.ne(release))
                state = pca(learned[f"{encoder}__{release}__{view}"], train, rank=10)
                learned_pcs.append(compress_features(scores(x[idx,0], state), scores(x[idx,1], state),
                    dict(encoder=encoder, view=view, release=release, variant=variant)))
        if learned_pcs:
            pd.concat(learned_pcs, ignore_index=True).to_csv(out / "learned_low_rank_reliability.csv", index=False)
    with np.load(inputs / "prediction_halves.npz") as z:
        for key in z.files:
            variant, view = key.split("__")
            x = z[key]
            a, b = x[:, :1], x[:, 1:]
            # These are predictions in the common outcome unit. Retain both pooled and release estimates.
            for scope in ["pooled", *RELEASES]:
                idx = np.arange(len(x)) if scope == "pooled" else np.flatnonzero(labels == scope)
                if len(idx) >= 2:
                    prediction.append(dict(view=view, variant=variant, release=scope, n=len(idx), icc=icc(a[idx], b[idx])[0],
                                           pearson=correlations(a[idx], b[idx])[0],
                                           mean_abs_half_difference=np.abs(a[idx]-b[idx]).mean()))
    feature = pd.concat(features, ignore_index=True)
    feature.to_csv(out / "feature_reliability.csv.gz", index=False)
    frame = pd.DataFrame(norms)
    frame.to_csv(out / "representation_reliability.csv", index=False)
    pd.DataFrame(release_rows).to_csv(out / "per_release_reliability.csv", index=False)
    pd.concat(pcs, ignore_index=True).to_csv(out / "low_rank_reliability.csv", index=False)
    participants = pd.concat(quality_rows, ignore_index=True)
    participants.to_csv(out / "participant_reliability.csv.gz", index=False)
    from c3_demographic_information import association_table
    demographic = []
    for (encoder, view), rows in participants.groupby(["encoder", "view"], sort=False):
        df = training_people.merge(rows[["subject_id", "centered_cosine"]], on="subject_id",
                                   validate="one_to_one").dropna(subset="centered_cosine")
        if len(df) > len(QUALITY) + df.release.nunique() + 2:
            demographic.append(association_table(df.centered_cosine, [view], df, encoder=encoder,
                                                 scope="paired_within_recording_reliability"))
    if demographic:
        bh(pd.concat(demographic, ignore_index=True), ["encoder", "family"]).to_csv(
            out / "reliability_demographic_associations.csv", index=False)
    adjustments = []
    from scipy import stats
    nuisance = pd.get_dummies(people.release, drop_first=True, dtype=float).to_numpy()
    x = np.column_stack((np.ones(len(people)), nuisance, people[["age", "gender", *QUALITY]]))
    inv = np.linalg.pinv(x)
    dof = len(people)-np.linalg.matrix_rank(x)
    leverage = np.sum(x*inv.T, axis=1).clip(max=1-1e-8)
    for (encoder, view), group in participants.groupby(["encoder", "view"], sort=False):
        y = group.set_index("subject_id").loc[people.subject_id, "centered_cosine"].to_numpy()
        if not np.isfinite(y).all():
            continue
        beta = inv @ y
        se = np.sqrt(np.square(inv[-len(QUALITY):]) @ np.square((y-x@beta)/(1-leverage)))
        value = beta[-len(QUALITY):]
        critical = stats.t.ppf(.975, dof)
        adjustments.append(pd.DataFrame(dict(encoder=encoder, view=view, covariate=QUALITY, n=len(y),
            beta=value, ci_low=value-critical*se, ci_high=value+critical*se, p=2*stats.t.sf(np.abs(value/se), dof))))
    if adjustments:
        bh(pd.concat(adjustments, ignore_index=True), ["encoder"]).to_csv(out / "quality_associations.csv", index=False)
    comparisons = []
    for encoder in ("backbone", "common"):
        d = participants[participants.encoder.eq(encoder)].pivot(index="subject_id", columns="view", values="centered_cosine")
        if d.empty:
            continue
        d = d.loc[people.subject_id]
        delta = (d.rest_change-d.change).to_numpy()
        ci = np.nanquantile(np.nanmean(delta[bulk], axis=1), [.025, .975])
        comparisons.append(dict(encoder=encoder, first="rest_change", second="change", metric="centered_cosine",
                                mean_difference=np.nanmean(delta), ci_low=ci[0], ci_high=ci[1], n=np.isfinite(delta).sum()))
    pd.DataFrame(comparisons).to_csv(out / "paired_reliability_comparisons.csv", index=False)
    pd.DataFrame(prediction).to_csv(out / "prediction_reliability.csv", index=False)
    for variant, name in (("matched", "matched_window_sensitivity"), ("temporal", "temporal_block_sensitivity")):
        frame[frame.variant.eq(variant)].to_csv(out / f"{name}.csv", index=False)
    per_feature = feature.groupby(["encoder", "view", "variant", "release"])[["pearson", "spearman", "icc"]]
    summary = per_feature.quantile([0.25, 0.5, 0.75]).rename_axis(index=[*["encoder", "view", "variant", "release"], "quantile"]).reset_index()
    summary.to_csv(out / "feature_reliability_summary.csv", index=False)
    pd.DataFrame(feature_intervals).to_csv(out / "feature_reliability_intervals.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    primary = feature.query("encoder == 'backbone' and variant == 'split_00' and release == 'pooled'")
    for view in VIEWS:
        ax.hist(primary.loc[primary.view.eq(view), "icc"], bins=np.linspace(-1, 1, 45), histtype="step",
                color=PALETTE[view], label=view, density=True)
    ax.set(xlabel="Feature-level absolute-agreement ICC", ylabel="Density")
    ax.legend(frameon=False, fontsize=8)
    figures(out, "feature_reliability", fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for offset, variant in enumerate((VARIANTS[0], "matched", "temporal")):
        block = frame.query("encoder == 'backbone' and metric == 'centered_cosine' and variant == @variant").set_index("view").loc[list(VIEWS)]
        ax.errorbar(np.arange(len(VIEWS))+(offset-1)*0.17, block["mean"],
                    yerr=[block["mean"]-block.ci_low, block.ci_high-block["mean"]], fmt="o", label=variant)
    ax.set(xticks=np.arange(len(VIEWS)), xticklabels=VIEWS, ylabel="Mean centered half-to-half cosine")
    ax.legend(frameon=False)
    figures(out, "matched_window_reliability", fig)
    report(out, "C2 Split-half representation reliability", [
        f"The analysis includes {len(people)} participants with at least two raw-sample-disjoint windows per half in each condition.",
        "Feature statistics include Pearson, Spearman and uncorrected absolute-agreement ICC(A,1). Negative estimates are retained. "
        "Learned features are compared within held-out encoder folds. Participant matching uses direction A to B.",
        "Ten paired time-stratified splits assess assignment sensitivity. Matched counts use the largest feasible even number. "
        "Early and late windows provide a sensitivity to recording nonstationarity.",
        "The percentile intervals resample participant pairs within release. Estimates concern within-recording repeatability."
    ])
    return dict(n=len(people), designs=len(VARIANTS), feature_rows=len(feature))

if __name__ == "__main__":
    experiment_cli("c2", run)
