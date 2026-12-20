"""Shared paired token encoder and training-only demographic transformation."""
from typing import NamedTuple
import numpy as np
import pandas as pd
import torch
import train_t1_loro as B
import train_t1_change_loro as D
from train_t1_loro import require


def demographic_transform(age, sex, train):
    mean = float(age[train].mean())
    std = float(age[train].std(ddof=0))
    require(np.isfinite(std) and std > 0, 'Degenerate training age')
    return np.column_stack(((age - mean) / std, sex)).astype(np.float32), mean, std


class PairedWithDemo(NamedTuple):
    eeg: torch.Tensor
    demo: torch.Tensor

    def to(self, device):
        return PairedWithDemo(self.eeg.to(device), self.demo.to(device))


class FusionT1(D.ORIGINAL_T1):
    def __init__(self, variant, demographic):
        require(variant in ('movie', 'post') and not demographic, 'Expected a paired EEG representation')
        super().__init__(2)
        self.variant = variant
        self.demographic = demographic
        self.feature = 'rest_change'

    def eeg_features(self, x):
        pooled = D.pool(self.projection, x)
        if self.variant == 'post':
            return D.DifferenceT1.features(self, pooled)
        return pooled.flatten(start_dim=1)

    def forward(self, x):
        return self.head(self.eeg_features(x)).squeeze(-1)


def attach_demographic_dataset(current_demographics):
    original = B.TokenDataset

    class LateFusionDataset(original):
        def __init__(self, *args):
            super().__init__(*args)
            self.demo = current_demographics()
            require(self.demo is not None, 'Demographic transform must be fit before constructing a dataset')

        def __getitem__(self, position):
            tokens, y = super().__getitem__(position)
            return PairedWithDemo(tokens, torch.from_numpy(self.demo[self.indices[position]])), y

    B.TokenDataset = LateFusionDataset


def read_demographics(people, path):
    """Use a supplied participant metadata table, in cache order."""
    demo = pd.read_csv(path, sep='\t' if path.suffix == '.tsv' else ',',
                       float_precision='round_trip')
    if 'subject_id' not in demo:
        demo = demo.rename(columns={'participant_id': 'subject_id'})
    if 'release' not in demo:
        demo = demo.rename(columns={'release_number': 'release'})
    if 'category' not in demo:
        demo = demo.rename(columns={'sex': 'category'})
    demo = demo[demo.subject_id.isin(people.subject_id)].set_index('subject_id', verify_integrity=True).loc[people.subject_id]
    require(np.array_equal(demo.release, people.release) and demo.category.isin(['F', 'M']).all(),
            'Recorded Gender or release metadata missing or inconsistent')
    age = demo.age.to_numpy(float)
    require(np.isfinite(age).all() and (age > 0).all(), 'Missing or invalid age')
    return age, demo.category.eq('M').to_numpy(float)


def scopes(labels, release):
    """Mirrors the frozen cyclic inner validation split, in canonical participant order."""
    k = B.RELEASES.index(release)
    validation = {B.RELEASES[(k+i)%len(B.RELEASES)] for i in (1,2)}
    outer_train = np.flatnonzero(labels!=release)
    test = np.flatnonzero(labels==release)
    val = np.flatnonzero(np.isin(labels,list(validation)))
    inner_train = np.flatnonzero(~np.isin(labels,[release,*validation]))
    return inner_train,val,outer_train,test
