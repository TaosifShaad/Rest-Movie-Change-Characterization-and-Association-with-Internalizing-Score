"""Frozen paired Rest + post-projection Change T1 TokenFCN."""
import torch
import train_t1_loro as B
from train_t1_loro import require

ORIGINAL_T1 = B.TokenFCN
FEATURES = {'rest_change': 2}


def pool(projection, x):
    require(tuple(x.shape[1:]) == (2, *B.TOKEN_SHAPE), 'Expected paired Rest/Movie token axes')
    return torch.relu(projection(x)).mean(dim=2)


class DifferenceT1(ORIGINAL_T1):
    def __init__(self, feature):
        super().__init__(FEATURES[feature])
        self.feature = feature

    def features(self, pooled):
        rest, movie = pooled.unbind(dim=1)
        change = movie - rest
        if self.feature == 'rest_change':
            return torch.stack((rest, change), dim=1).flatten(start_dim=1)
        raise ValueError('Expected rest_change')

    def forward(self, x):
        return self.head(self.features(pool(self.projection, x))).squeeze(-1)


def main():
    parser = B.parser_for(__doc__, FEATURES)
    args = parser.parse_args()
    people = B.load_participants(args)
    B.TokenFCN = lambda n: DifferenceT1(args.feature_type)
    B.train(args, people, ['rest', 'movie'], 'DifferenceT1', checkpoints=True)


if __name__ == '__main__':
    main()
