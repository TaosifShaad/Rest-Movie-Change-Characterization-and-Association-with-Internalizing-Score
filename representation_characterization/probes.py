"""Nested release probes, paired uncertainty, and descriptive regression utilities."""
import itertools

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from common import DRAWS, HERE, RANKS, RELEASES, SEED, read_json, require
from geometry import pca, scores

PROTOCOL = read_json(HERE / "protocol.json")


def standardize(a, tr):
    a = np.asarray(a, dtype=float)
    if a.shape[1] == 0:
        return a
    scale = a[tr].std(0)
    return (a-a[tr].mean(0))/np.where(scale > 1e-12, scale, 1)


def design(pc, nuisance, tr):
    return np.concatenate((standardize(nuisance, tr), standardize(pc, tr)), axis=1)


def ridge_predictions(x, y, tr, te, alphas):
    mean_x, mean_y = x[tr].mean(0), y[tr].mean(0)
    x_tr = x[tr]-mean_x
    eig, axes = np.linalg.eigh(x_tr.T @ x_tr)
    projection = (x[te]-mean_x) @ axes
    rhs = axes.T @ x_tr.T @ (y[tr]-mean_y)
    return np.stack([projection @ (rhs/(eig[:, None]+alpha)) + mean_y for alpha in alphas])


def logistic_predictions(x, y, tr, te, grid):
    if x.shape[1] == 0:
        return np.full((len(grid), len(te), 1), y[tr].mean())
    require(len(np.unique(y[tr])) == 2, "Training recorded Gender has one category")
    result = []
    for c in grid:
        mod = LogisticRegression(C=c, max_iter=500, solver="lbfgs").fit(x[tr], y[tr, 0])
        result.append(mod.predict_proba(x[te])[:, 1, None])
    return np.stack(result)


def probe(y, labels, nuisance, raw, outer_scores, binary=False, inner_cache=None):
    """The saved outer score array must be fitted solely on the matching outer training set."""
    y = np.asarray(y, dtype=float).reshape(len(labels), -1)
    full = np.full_like(y, np.nan)
    baseline = np.full_like(y, np.nan)
    choices = {}
    grid = PROTOCOL["logistic_C_grid" if binary else "ridge_alpha_grid"]
    fixed = PROTOCOL["level2_fixed"]["logistic_C" if binary else "ridge_alpha"]
    predict = logistic_predictions if binary else ridge_predictions
    inner_cache = {} if inner_cache is None else inner_cache
    for release in RELEASES:
        tr, te = np.flatnonzero(labels != release), np.flatnonzero(labels == release)
        if raw is None:
            trial = [fixed]
            selected = np.zeros(y.shape[1], dtype=int)
            selected_base = selected
        else:
            trial = grid
            errors = np.zeros((len(grid), y.shape[1]))
            base_errors = np.zeros_like(errors)
            for validation in RELEASES:
                if validation == release:
                    continue
                inner = np.flatnonzero((labels != release) & (labels != validation))
                valid = np.flatnonzero(labels == validation)
                pair = tuple(sorted((release, validation)))
                if pair not in inner_cache:
                    inner_cache[pair] = scores(raw, pca(raw, inner, rank=10))
                pc = inner_cache[pair]
                base_x = standardize(nuisance, inner)
                full_x = design(pc, nuisance, inner)
                for tally, x in ((errors, full_x), (base_errors, base_x)):
                    pred = predict(x, y, inner, valid, grid)
                    if binary:
                        tally[:, 0] += [log_loss(y[valid, 0], p[:, 0], labels=[0, 1]) for p in pred]
                    else:
                        tally += np.square(pred-y[valid]).mean(1)
            selected, selected_base = errors.argmin(0), base_errors.argmin(0)
        x = design(outer_scores[release][:, :10], nuisance, tr)
        base_x = standardize(nuisance, tr)
        cols = np.arange(y.shape[1])
        full[te] = predict(x, y, tr, te, trial)[selected, :, cols].T
        baseline[te] = predict(base_x, y, tr, te, trial)[selected_base, :, cols].T
        choices[release] = dict(full=[trial[i] for i in selected], baseline=[trial[i] for i in selected_base])
    require(np.isfinite(full).all() and np.isfinite(baseline).all(), "Incomplete out-of-fold predictions")
    return full, baseline, choices


def paired(y, pred, baseline, groups):
    """Release resampling and exact equal-release sign-flip, vectorized across targets."""
    y = np.asarray(y, dtype=float).reshape(len(groups), -1)
    delta = np.square(y-pred)-np.square(y-baseline)
    subjects = [np.flatnonzero(groups == lab) for lab in sorted(set(groups))]
    sizes = np.array([len(idx) for idx in subjects])
    totals = np.stack([delta[idx].sum(0) for idx in subjects])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(sizes), size=(DRAWS, len(sizes)))
    weights = np.stack([(draws == i).sum(1) for i in range(len(sizes))], axis=1)
    cluster = (weights @ totals)/(weights @ sizes)[:, None]
    proportions = totals / sizes[:, None]
    signs = np.array(list(itertools.product((1, -1), repeat=len(sizes))))
    permuted = signs @ proportions / len(sizes)
    p = (np.abs(permuted) >= np.abs(proportions.mean(0))-1e-15).mean(0)
    variance = y.var(0)
    lo, hi = np.quantile(cluster, [0.025, 0.975], axis=0)
    return dict(delta_mse=delta.mean(0), delta_r2=-delta.mean(0)/variance,
                delta_mse_low=lo, delta_mse_high=hi, delta_r2_low=-hi/variance,
                delta_r2_high=-lo/variance, paired_p=p)


def partial(x, y, nuisance):
    """Classical nested OLS F test, partial R² and bias-adjusted partial R²."""
    a = np.column_stack((np.ones(len(y)), nuisance))
    b = np.column_stack((a, x))
    rss = []
    ranks = []
    for z in (a, b):
        beta, _, rank, _ = np.linalg.lstsq(z, y, rcond=None)
        rss.append(np.square(y-z@beta).sum(0))
        ranks.append(rank)
    dfn, dfd = ranks[1]-ranks[0], len(y)-ranks[1]
    require(dfn > 0 and dfd > 0, "Nested regression degrees of freedom")
    raw = np.maximum(0, 1-rss[1]/rss[0])
    adj = 1-(rss[1]/dfd)/(rss[0]/(dfn+dfd))
    f = raw/np.maximum(1-raw, np.finfo(float).eps)*dfd/dfn
    # Invert the noncentral F distribution for a model-based interval.
    from scipy.special import ncfdtrinc
    f = np.atleast_1d(f)
    limits = np.column_stack([ncfdtrinc(dfn, dfd, tail, f) for tail in (0.975, 0.025)])
    limits = np.maximum(limits, 0)
    require(np.isfinite(limits).all(), "Nonfinite noncentral F interval")
    ci = limits / (limits + len(y))
    return raw, adj, stats.f.sf(f, dfn, dfd), ci


def bh(table, groups, p="p"):
    table = table.copy()
    table["q"] = np.nan
    for _, group in table.groupby(groups, sort=False):
        value = group[p].dropna().sort_values()
        n = len(value)
        if n:
            q = np.minimum.accumulate((value.to_numpy()*n/np.arange(1, n+1))[::-1])[::-1].clip(0, 1)
            table.loc[value.index, "q"] = q
    return table
