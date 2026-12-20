"""Frozen fold-local TokenFCN projections and prediction heads."""
import numpy as np
import torch
from torch import nn
from common import require, views, RELEASES


def normalizer(arrays, train):
    sums = np.zeros(512)
    squares = np.zeros(512)
    total = 0
    for array in arrays:
        for i in train:
            sample = np.asarray(array[i], dtype=np.float32)
            sums += sample.sum(axis=(0,1), dtype=np.float64)
            squares += np.square(sample, dtype=np.float64).sum(axis=(0,1))
            total += sample.shape[0]*sample.shape[1]
    mean = sums/total
    std = np.sqrt(np.maximum(squares/total-mean**2, 0))
    std[std == 0] = 1
    return mean.astype(np.float32), std.astype(np.float32)


def load_checkpoints(args, people, caches):
    from pathlib import Path
    states = {}
    for specification in args.encoder:
        feature, directory = specification.split("=", 1)
        require(feature in ("change","rest_change","rest_prechange"), "Unsupported learned view")
        for release in RELEASES:
            state = torch.load(Path(directory)/f"{release}_t1.pt", map_location="cpu", weights_only=True)
            require(state["release"] == release and state["target"] == "internalizing", "Checkpoint fold/target")
            model = nn.Module()
            model.projection = nn.Linear(512,64)
            model.head = nn.Sequential(nn.Linear(256 if feature == "change" else 512,64), nn.ReLU(),
                                       nn.Dropout(), nn.Linear(64,16), nn.ReLU(), nn.Dropout(), nn.Linear(16,1))
            model.load_state_dict(state["model"], strict=True)
            model.eval().requires_grad_(False)
            mean, std = state["mean"].numpy(), state["std"].numpy()
            train = people.loc[people.release.ne(release), "cache_index"].to_numpy()
            expected = normalizer([caches["rest"],caches["movie"]], train)
            np.testing.assert_allclose(mean, expected[0], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(std, expected[1], rtol=1e-5, atol=1e-6)
            states[feature,release] = model, mean, std
    return states


@torch.inference_mode()
def encode(state, rest, movie, feature):
    model, mean, std = state
    r = torch.from_numpy((rest-mean)/std)
    m = torch.from_numpy((movie-mean)/std)
    if feature == "rest_prechange":
        pooled = torch.relu(model.projection(torch.stack((r,m-r),dim=1))).mean(dim=2)
        return {feature: pooled.flatten(1).numpy()}
    pooled = torch.relu(model.projection(torch.stack((r,m),dim=1))).mean(dim=2)
    return views(pooled[:,0].flatten(1).numpy(), pooled[:,1].flatten(1).numpy())
