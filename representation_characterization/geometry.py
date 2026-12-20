"""Deterministic train-scoped PCA and metrics in explicit coordinates."""
import numpy as np
from sklearn.utils.extmath import randomized_svd

from common import SEED, require


def pca(x, train, rank=40, scaling="standardized"):
    z = np.asarray(x[train], dtype=np.float64)
    mean = z.mean(0)
    z -= mean
    scale = z.std(0) if scaling == "standardized" else np.ones(z.shape[1])
    scale[scale < 1e-12] = 1
    z /= scale
    rank = min(rank, len(z)-1, z.shape[1])
    require(rank > 0 and np.isfinite(z).all(), "PCA training array")
    _, singular, axes = randomized_svd(z, n_components=rank, n_iter=5, n_oversamples=12,
                                       flip_sign=False, random_state=SEED)
    axes *= np.sign(axes[np.arange(rank), np.abs(axes).argmax(1)])[:, None]
    variance = singular**2 / (len(z)-1)
    total = np.square(z).sum() / (len(z)-1)
    return dict(mean=mean, scale=scale, components=axes, variance=variance, fraction=variance/total)


def scores(x, state, rank=10):
    return ((x-state["mean"])/state["scale"]) @ state["components"][:rank].T


def reconstruction(x, state, rank):
    z = (x-state["mean"])/state["scale"]
    axes = state["components"][:rank]
    error = np.square(z - z @ axes.T @ axes).sum()
    return float(error/z.size), float(1-error/np.square(z).sum())


def raw_basis(state, rank):
    # Convert reconstruction directions to original feature units before orthonormalizing.
    return np.linalg.qr((state["components"][:rank]*state["scale"]).T, mode="reduced")[0]


def overlap(first, second):
    cosine = np.linalg.svd(first.T @ second, compute_uv=False).clip(0, 1)
    return np.degrees(np.arccos(cosine)), np.mean(cosine**2)


def key_parts(key):
    encoder, release, view = key.split("__")
    return encoder, release, view


def group_learned(bundle):
    groups = {}
    for key in bundle.files:
        encoder, release, view = key_parts(key)
        groups.setdefault((encoder, view), {})[release] = key
    return groups
