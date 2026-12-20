"""Internal demographic B2 Ridge component for learned late fusion."""
import numpy as np
from scipy.linalg import eigh, solve

import train_t1_loro as B
from train_t1_loro import require

GRID = np.logspace(-2, 6, 33)
MIN_INNER_TRAINING = 20


def split(labels, population, release):
    held = labels[population] == release
    return population[~held], population[held]


def demographic_partition(age_category, train, held):
    age, category = age_category
    center = age[train].mean()
    scale = max(age[train].std(), 1e-12)
    return (np.c_[(age[train]-center)/scale, category[train]],
            np.c_[(age[held]-center)/scale, category[held]], dict(age_center=center, age_scale=scale))


def ridge_path(x, test, y):
    target_center = y.mean()
    y = y-target_center
    if x.shape[1] <= x.shape[0]:
        values, vectors = eigh(x.T@x, driver="evd", check_finite=False)
        lhs, rhs = test@vectors, vectors.T@(x.T@y)
    else:
        values, vectors = eigh(x@x.T, driver="evd", check_finite=False)
        lhs, rhs = (test@x.T)@vectors, vectors.T@y
    return target_center + lhs @ (rhs[:, None]/(np.maximum(values, 0)[:, None]+GRID))


def losses(a, b, y, train, held):
    return ((ridge_path(a, b, y[train])-y[held, None])**2).mean(axis=0)


def model_partition(demo):
    da, db, state = demo
    center, scale = da.mean(axis=0), np.ones(da.shape[1])
    return da-center, db-center, dict(state, center=center, scale=scale)


def fit(choice, demo, y, train, held):
    a, b, state = model_partition(demographic_partition(demo, train, held))
    center = y[train].mean()
    gram = a.T@a
    gram.flat[::len(gram)+1] += choice["alpha"]
    coef = solve(gram, a.T@(y[train]-center), assume_a="pos")
    state.update(coef=coef, target_center=center)
    return state, center+b@coef, float(np.mean((center+a@coef-y[train])**2))


def tune(demo, labels, y, population, releases):
    inner = []
    for release in sorted(set(releases)):
        a, b = split(labels, population, release)
        require(len(a) > MIN_INNER_TRAINING and len(b) and set(labels[a]) == set(releases)-{release},
                f"Invalid demographic inner {release} roster")
        inner.append((release, a, b, demographic_partition(demo, a, b)))
    rows = []
    for _, a, b, demographics_fold in inner:
        train, held, _ = model_partition(demographics_fold)
        rows.append(losses(train, held, y, a, b))
    loss_grid = np.stack(rows)
    require(np.isfinite(loss_grid).all(), "Nonfinite inner MSE")
    mean_loss = loss_grid.mean(axis=0)
    alpha_index = int(mean_loss.argmin())
    choice = dict(view="B2", rank=0, alpha=float(GRID[alpha_index]), inner_mse=float(mean_loss.min()))
    trace = {"rank_0": loss_grid, "inner_releases": np.array([r for r, *_ in inner])}
    roles = [{"validation": r, "train": a.tolist(), "held": b.tolist()} for r, a, b, _ in inner]
    return choice, trace, roles



def ridge_predict(demo, labels, y, fit_indices, held, forbidden):
    fit_releases, held_releases = set(labels[fit_indices]), set(labels[held])
    require(fit_releases.isdisjoint(held_releases|set(forbidden)) and len(fit_indices)>0 and len(held)>0,
            'A demographic fit used forbidden releases')
    # Restrict target visibility and tuning releases to the fitting partition.
    bounded_y = np.full_like(y, np.nan)
    bounded_y[fit_indices] = y[fit_indices]
    releases = tuple(r for r in B.RELEASES if r in fit_releases)
    choice,trace,tuning = tune(demo,labels,bounded_y,fit_indices,releases)
    require({r['validation'] for r in tuning}==fit_releases, 'Demographic penalty scope')
    for row in tuning:
        valid = fit_indices[labels[fit_indices]==row['validation']]
        train = fit_indices[labels[fit_indices]!=row['validation']]
        require(row['train']==train.tolist() and row['held']==valid.tolist()
                and set(labels[train]).isdisjoint(set(forbidden)|held_releases), 'Demographic tuning leakage')
    state,pred,_ = fit(choice,demo,bounded_y,fit_indices,held)
    require(np.isfinite(pred).all(), 'Demographic predictions nonfinite')
    record = dict(fit_releases=sorted(fit_releases,key=B.RELEASES.index),
                  prediction_releases=sorted(held_releases,key=B.RELEASES.index), fit_indices=fit_indices.tolist(),
                  prediction_indices=held.tolist(), tuning=tuning, choice=choice,
                  penalty_grid=GRID.tolist(), mean_tuning_mse=trace['rank_0'].mean(axis=0).tolist(),
                  state={k:np.asarray(v).tolist() for k,v in state.items()})
    return pred,record
