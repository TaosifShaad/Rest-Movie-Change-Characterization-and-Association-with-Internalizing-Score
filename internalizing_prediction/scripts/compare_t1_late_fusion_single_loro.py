"""Consolidated internalizing results for the four retained representations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import train_t1_loro as B
from compare_t1_loro import paired, delta_r2_release_interval, holm

STRATEGIES = ('EEG-only', 'M2', 'Learned fusion')
REPRESENTATIONS = ('rest', 'movie', 'rest_movie', 'rest_change')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True,
                        help='CSV: strategy, representation, directory; twelve EEG runs and optional demographic FCN')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--comparison-plan', type=Path,
                        help='Optional complete families: first_strategy, first_representation, second_strategy, second_representation, family, family_size')
    args = parser.parse_args()
    runs = pd.read_csv(args.runs)
    keys = list(zip(runs.strategy, runs.representation))
    eeg_keys = {(s, r) for s in STRATEGIES for r in REPRESENTATIONS}
    reference_key = ('Reference', 'demographic_fcn')
    B.require(len(keys) == len(set(keys)) and set(keys) in (eeg_keys, eeg_keys | {reference_key}),
              'Expected twelve distinct EEG model runs and optional demographic FCN reference')
    frames = {}
    for row in runs.itertuples():
        name = 'predictions_learned.csv' if row.strategy == 'Learned fusion' else 'predictions.csv'
        directory = Path(row.directory)
        frame = pd.read_csv(directory / name, float_precision='round_trip').set_index('subject_id', verify_integrity=True)
        frames[row.strategy, row.representation] = frame
    ref = frames['Learned fusion', 'rest']
    y, labels = ref.actual_score.to_numpy(), ref.release.to_numpy()
    predictions = {}
    for key, frame in frames.items():
        B.require(set(frame.index) == set(ref.index), f'Participant alignment: {key}')
        frame = frame.loc[ref.index]
        B.require(np.array_equal(frame.release, labels)
                  and np.array_equal(frame.actual_score.to_numpy(np.float32), y.astype(np.float32))
                  and np.isfinite(frame.predicted_score).all(), f'Target or release alignment: {key}')
        predictions[key] = frame.predicted_score.to_numpy()
    pooled, per_release = [], []
    for (strategy, representation), pred in predictions.items():
        common = dict(strategy=strategy, representation=representation)
        pooled.append(dict(**common, n=len(y), **B.metrics(y, pred)))
        for release in sorted(set(labels), key=lambda r: (int(r[1:]) if r.startswith('R') and r[1:].isdigit() else float('inf'), r)):
            ix = labels == release
            per_release.append(dict(**common, release=release, n=int(ix.sum()), **B.metrics(y[ix], pred[ix])))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(pooled).to_csv(out / 'pooled_metrics.csv', index=False)
    pd.DataFrame(per_release).to_csv(out / 'per_release_metrics.csv', index=False)
    if args.comparison_plan is not None:
        plan = pd.read_csv(args.comparison_plan)
        pairs, release_pairs = [], []
        for family, group in plan.groupby('family', sort=False):
            B.require(group.family_size.eq(len(group)).all(), f'Incomplete multiplicity family: {family}')
            family_rows = []
            for row in group.itertuples():
                first = row.first_strategy, row.first_representation
                second = row.second_strategy, row.second_representation
                a, b = predictions[first], predictions[second]
                stats, deltas = paired(y, a, b, labels)
                stats['delta_r2_release_ci_low'], stats['delta_r2_release_ci_high'] = delta_r2_release_interval(y, a, b, labels)
                meta = dict(family=family, first_strategy=first[0], first_representation=first[1],
                            second_strategy=second[0], second_representation=second[1])
                family_rows.append(dict(**meta, **stats))
                release_pairs.extend(dict(**meta, release=r, delta_mse=float(d)) for r, d in zip(sorted(set(labels)), deltas))
            for row, p in zip(family_rows, holm([r['release_sign_flip_p'] for r in family_rows])):
                row['family_holm_p'] = float(p)
            pairs.extend(family_rows)
        pd.DataFrame(pairs).to_csv(out / 'paired_comparisons.csv', index=False)
        pd.DataFrame(release_pairs).to_csv(out / 'per_release_paired.csv', index=False)


if __name__ == '__main__':
    main()
