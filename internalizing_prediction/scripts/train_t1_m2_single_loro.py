"""Single-condition frozen T1 EEG-demographic interaction FCN."""
import torch
import train_t1_loro as B
import train_t1_interactions_loro as I
from train_t1_loro import require


class SingleM2(I.InteractionT1):
    def __init__(self,mode):
        super().__init__(mode,'m2',770)

    def eeg_features(self,x):
        require(tuple(x.shape[1:])==(1,*B.TOKEN_SHAPE),'Expected a single condition')
        return torch.relu(self.projection(x)).mean(dim=2).flatten(start_dim=1)


def main():
    from pathlib import Path
    parser = B.parser_for(__doc__, ('rest_m2_interaction', 'movie_m2_interaction'))
    parser.add_argument('--demographics', type=Path, required=True)
    args = parser.parse_args()
    people = B.load_participants(args)
    mode = args.feature_type.split('_')[0]
    I.train(args, people, lambda _: SingleM2(mode), [mode])


if __name__ == '__main__':
    main()
