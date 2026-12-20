"""Frozen T1 EEG-demographic interaction FCN and demographic-only FCN."""
import numpy as np
import torch
from torch import nn
import train_t1_loro as B
import demographics as P
from train_t1_loro import require

STEMS = ('rest_movie', 'rest_change')
ENCODINGS = ('movie', 'post')


def head_layers(width):
    return nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Dropout(B.DROPOUT),
                         nn.Linear(64,16),nn.ReLU(),nn.Dropout(B.DROPOUT),nn.Linear(16,1))


class InteractionT1(P.FusionT1):
    def __init__(self, variant, family, width):
        nn.Module.__init__(self)
        self.projection = nn.Linear(512,B.TOKEN_DIM)
        self.head = head_layers(width)
        self.variant = variant
        self.feature = 'rest_change'
        self.family = family

    def features(self, x):
        eeg = self.eeg_features(x.eeg)
        expected = 3
        require(x.demo.shape==(len(eeg),expected),'Invalid demographic tensor shape')
        age,gender = x.demo[:,0:1],x.demo[:,1:2]
        blocks = [eeg,age,gender,age*eeg]
        blocks.append(x.demo[:,2:3]*eeg)
        return torch.cat(blocks,dim=1)

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


class DemographicFCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = head_layers(2)

    def forward(self,x):
        return self.head(x).squeeze(-1)


def demo_inputs(age,sex,train,family):
    values,mean,std=P.demographic_transform(age,sex,train)
    gender_mean=float(sex[train].mean())
    if family=='m2':
        values=np.column_stack((values,sex-gender_mean)).astype(np.float32)
    return values,dict(age_mean=mean,age_std=std,gender_mean=gender_mean if family=='m2' else None)


def packed_dataset(get_demo, control):
    if not control:
        P.attach_demographic_dataset(get_demo)
        return
    class Dataset(B.TokenDataset):
        def __init__(self,*args):
            super().__init__(*args)
            self.demo=get_demo()
            require(self.demo is not None,'Unfitted demographic transform')
        def __getitem__(self,k):
            idx=self.indices[k]
            return torch.from_numpy(self.demo[idx]),torch.tensor(self.y[idx],dtype=torch.float32)
    B.TokenDataset=Dataset


def train(args, people, model_factory, conditions, control=False):
    """Attach the original fold-local demographic dataset to the shared T1 fit."""
    age, gender = P.read_demographics(people, args.demographics)
    labels = people.release.to_numpy()
    family = 'd0' if control else 'm2'
    current = None
    records = []
    fit = B.fit_model
    normalize = B.token_normalizer

    def fitted(arrays, y, indices, mean, std, device, seed, **kw):
        nonlocal current
        name = kw['run_name']
        release, stage = name.split('_')[0], name.split('_')[-1]
        inner, val, outer, _ = P.scopes(labels, release)
        require(np.array_equal(indices, inner if stage == 'validation' else outer)
                and (stage != 'validation' or np.array_equal(kw['val_idx'], val)), f'Demographic fit scope: {name}')
        current, stats = demo_inputs(age, gender, indices, family)
        records.append(dict(release=release, stage=stage, **stats))
        return fit(arrays, y, indices, mean, std, device, seed, **kw)

    def checked(arrays, indices):
        if control:
            require(not arrays, 'Demographic-only model received EEG')
            return np.empty(0, np.float32), np.empty(0, np.float32)
        require(len(arrays) == len(conditions), 'Wrong number of EEG conditions')
        return normalize(arrays, indices)

    packed_dataset(lambda: current, control)
    B.TokenFCN = model_factory
    B.fit_model = fitted
    B.token_normalizer = checked
    B.train(args, people, conditions, 'DemographicFCN' if control else 'InteractionT1', checkpoints=True)
    require(len(records) == 2 * len(B.RELEASES), 'Incomplete demographic fit scopes')
    B.write_json(args.output_dir / 'demographic_preprocessing.json',
                 dict(records=records, interaction_gender_centered=not control))


def main():
    from pathlib import Path
    parser = B.parser_for(__doc__, ('rest_movie_m2_interaction', 'rest_change_m2_interaction', 'demographic_only_fcn'))
    parser.add_argument('--demographics', type=Path, required=True)
    args = parser.parse_args()
    people = B.load_participants(args)
    control = args.feature_type == 'demographic_only_fcn'
    variant = 'movie' if args.feature_type == 'rest_movie_m2_interaction' else 'post'
    train(args, people, lambda _: DemographicFCN() if control else InteractionT1(variant, 'm2', 1538),
          [] if control else ['rest', 'movie'], control=control)


if __name__ == '__main__':
    main()
