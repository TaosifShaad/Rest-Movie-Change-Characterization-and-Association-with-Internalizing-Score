"""Paired prediction statistics from the frozen T1 comparisons."""
import itertools
import numpy as np
from sklearn.metrics import r2_score
from train_t1_loro import require

BOOTSTRAP_SEED = 943
DRAWS = 2000


def sign_flip_exact(values):
    signs = np.array(list(itertools.product((1, -1), repeat=len(values))))
    return float(np.mean(np.abs((signs * values).mean(axis=1)) >= abs(np.mean(values)) - 1e-15))


def paired(y, first, second, releases):
    """Paired release and within-release participant bootstrap."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = [np.flatnonzero(releases == r) for r in sorted(set(releases))]
    draws = rng.integers(len(groups), size=(DRAWS, len(groups)))
    stratified = [g[rng.integers(len(g), size=(DRAWS, len(g)))] for g in groups]
    delta = (y - first) ** 2 - (y - second) ** 2
    sizes = np.array([len(g) for g in groups])
    totals = np.array([delta[g].sum() for g in groups])
    cluster = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    participant = sum(delta[g].sum(axis=1) for g in stratified) / len(y)
    rc, pc = np.quantile(cluster, [.025, .975]), np.quantile(participant, [.025, .975])
    var = np.mean((y - y.mean()) ** 2)
    per = np.array([delta[releases == r].mean() for r in sorted(set(releases))])
    return dict(n=len(y), delta_r2=float(r2_score(y, first) - r2_score(y, second)), delta_mse=float(delta.mean()),
                release_ci_low=float(rc[0]), release_ci_high=float(rc[1]),
                participant_ci_low=float(pc[0]), participant_ci_high=float(pc[1]),
                delta_r2_release_ci_low=float(-rc[1] / var), delta_r2_release_ci_high=float(-rc[0] / var),
                releases_improved=int((per < 0).sum()), release_sign_flip_p=sign_flip_exact(per),
                draws=DRAWS, seed=BOOTSTRAP_SEED), per


def delta_r2_release_interval(y, first, second, releases):
    """Recompute the pooled R² denominator in each paired release-bootstrap draw."""
    groups = [np.flatnonzero(releases == release) for release in sorted(set(releases))]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(groups), size=(DRAWS, len(groups)))
    centered = y - y.mean()
    sse_gain = (y - second)**2 - (y - first)**2
    n, total, squares, gain = (np.array(values)[draws].sum(axis=1) for values in (
        [len(group) for group in groups],
        [centered[group].sum() for group in groups],
        [(centered[group]**2).sum() for group in groups],
        [sse_gain[group].sum() for group in groups],
    ))
    sst = squares - total**2 / n
    require(np.all(sst > 0), 'Zero target variance in a release-bootstrap sample')
    return [float(x) for x in np.quantile(gain / sst, [.025, .975])]


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted
