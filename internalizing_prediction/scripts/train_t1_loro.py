"""Frozen REVE-Base T1 TokenFCN internalizing prediction."""
import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

BASE_MODEL_ID = 'brain-bzh/reve-base'
BASE_MODEL_REVISION = 'dc2a075c287bb2f6c04ee5875bd79535a0f7dba6'
FROZEN_EXTRACTION = 'reve_base_spatiotemporal_v01'
TARGET_SCORE = 'internalizing'
SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 15
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001
TOKEN_DIM = 64
DROPOUT = 0.20
EPOCH_SELECTION = 'single_split'
RELEASES = ()
TOKEN_SHAPE = (128, 4, 512)
FEATURES = {'rest': ['rest'], 'movie': ['movie'], 'rest_movie': ['rest', 'movie']}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def outer_splits(releases):
    for fold, release in enumerate(RELEASES, start=1):
        train = np.flatnonzero(releases != release)
        test = np.flatnonzero(releases == release)
        if len(test) < 2 or set(releases[train]) != set(RELEASES) - {release}:
            raise ValueError(f'Invalid outer split: {release}')
        yield fold, release, train, test


def token_normalizer(arrays, train_idx):
    """Compute 512 feature-wise mean/std using training participants only."""
    total = 0
    sums = np.zeros(TOKEN_SHAPE[-1], dtype=np.float64)
    squares = np.zeros_like(sums)
    for array in arrays:
        for i in train_idx:
            sample = np.asarray(array[i], dtype=np.float32)
            sums += sample.sum(axis=(0, 1), dtype=np.float64)
            squares += np.square(sample, dtype=np.float64).sum(axis=(0, 1))
            total += sample.shape[0] * sample.shape[1]
    mean = sums / total
    variance = np.maximum(squares / total - mean**2, 0.0)
    std = np.sqrt(variance)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


class TokenDataset(Dataset):
    def __init__(self, arrays, indices, y, mean, std):
        self.arrays, self.indices = arrays, np.asarray(indices)
        self.y, self.mean, self.std = y, mean, std

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        i = self.indices[position]
        conditions = [(np.asarray(array[i]) - self.mean) / self.std for array in self.arrays]
        x = np.stack(conditions, axis=0).astype(np.float32)
        return torch.from_numpy(x), torch.tensor(self.y[i], dtype=torch.float32)


class TokenFCN(nn.Module):
    """Shared 512->64 token projection + ReLU, uniform mean over 128 electrodes, keep 4 patches, head 64-16-1."""
    def __init__(self, n_conditions):
        super().__init__()
        self.n_conditions = n_conditions
        self.projection = nn.Linear(TOKEN_SHAPE[-1], TOKEN_DIM)
        self.head = nn.Sequential(
            nn.Linear(n_conditions * 4 * TOKEN_DIM, 64), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(64, 16), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        if tuple(x.shape[1:]) != (self.n_conditions, *TOKEN_SHAPE):
            raise ValueError('Unexpected token input shape')
        x = torch.relu(self.projection(x))   # (B, C, 128, 4, 512) -> (B, C, 128, 4, 64)
        x = x.mean(dim=2)                    # uniform electrode pooling -> (B, C, 4, 64)
        x = x.flatten(start_dim=1)           # rest/movie 256, rest_movie 512
        return self.head(x).squeeze(-1)


def fit_model(arrays, y, train_idx, mean, std, device, seed,
              val_idx=None, epochs=MAX_EPOCHS, run_name='', history=None):
    torch.manual_seed(seed)
    model = TokenFCN(len(arrays)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.MSELoss()
    train_loader = DataLoader(
        TokenDataset(arrays, train_idx, y, mean, std),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed)
    )
    val_loader = None
    if val_idx is not None:
        val_loader = DataLoader(TokenDataset(arrays, val_idx, y, mean, std),
                                batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    best_loss, best_epoch, best_state, bad_epochs = float('inf'), 0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_total, train_count = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Nonfinite training loss')
            train_total += loss.item() * len(yb)
            train_count += len(yb)
            loss.backward()
            optimizer.step()
        train_mse = train_total / train_count
        val_mse, is_best = None, False
        if val_loader is not None:
            model.eval()
            val_total, val_count = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    error = criterion(model(xb), yb).item()
                    val_total += error * len(yb)
                    val_count += len(yb)
            val_mse = val_total / val_count
            if not np.isfinite(val_mse):
                raise RuntimeError('Nonfinite validation MSE')
            if val_mse < best_loss:
                best_loss, best_epoch = val_mse, epoch
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs, is_best = 0, True
            else:
                bad_epochs += 1
        if history is not None:
            history.append({'run_name': run_name, 'epoch': epoch,
                            'learning_rate': optimizer.param_groups[0]['lr'],
                            'train_mse': train_mse, 'val_mse': val_mse, 'is_new_best': is_best})
        print(f'{run_name}: epoch={epoch} train_MSE={train_mse:.6f} '
              f'val_MSE={val_mse if val_mse is not None else "N/A"}', flush=True)
        if val_loader is not None and bad_epochs >= PATIENCE:
            break
    if val_loader is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch, best_loss = epochs, None
    return model, best_epoch, best_loss, epoch


def predictions(model, arrays, idx, y, mean, std, device):
    loader = DataLoader(TokenDataset(arrays, idx, y, mean, std),
                        batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model.eval()
    result = []
    with torch.inference_mode():
        for xb, _ in loader:
            result.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(result)


def metrics(actual, predicted):
    mse = float(mean_squared_error(actual, predicted))
    return {'r2': float(r2_score(actual, predicted)), 'mse': mse,
            'mae': float(mean_absolute_error(actual, predicted)), 'rmse': float(np.sqrt(mse))}


def run_loro(people, arrays, device, checkpoint_dir=None):
    """Single-split policy: validation = next two releases (cyclic), early stopping with patience 15,
    then normalizer refit and final model refit on all outer-training releases for the selected epochs."""
    releases = people.release.to_numpy()
    y = people[TARGET_SCORE].to_numpy(np.float32)
    history, selection, fold_rows, pred_rows = [], [], [], []
    for outer_fold, release, train_idx, test_idx in outer_splits(releases):
        print(f'Outer: {release} train={len(train_idx)} test={len(test_idx)}', flush=True)
        k = RELEASES.index(release)
        validation_releases = {RELEASES[(k + 1) % len(RELEASES)], RELEASES[(k + 2) % len(RELEASES)]}
        val_mask = np.isin(releases[train_idx], list(validation_releases))
        tr, va = train_idx[~val_mask], train_idx[val_mask]
        require(len(tr) > 0 and len(va) > 0, 'Empty training or validation partition')
        require(set(releases[tr]).isdisjoint(set(releases[va])), 'Training/validation release leakage')
        require(release not in validation_releases and release not in set(releases[train_idx]), 'Test leakage')

        mean, std = token_normalizer(arrays, tr)                     # inner-training participants only
        _, best_epoch, best_mse, last_epoch = fit_model(
            arrays, y, tr, mean, std, device, SEED + 1, val_idx=va, epochs=MAX_EPOCHS,
            run_name=f'{release}_validation', history=history)
        require(1 <= best_epoch <= last_epoch <= MAX_EPOCHS, 'Invalid validation epoch selection')
        epochs = best_epoch

        mean, std = token_normalizer(arrays, train_idx)              # all outer-training participants
        seed = SEED + 100 + outer_fold
        model, _, _, ran = fit_model(arrays, y, train_idx, mean, std, device, seed,
                                     epochs=epochs, run_name=f'{release}_final', history=history)
        require(ran == epochs, 'Final training duration mismatch')
        if checkpoint_dir is not None:
            torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                            mean=torch.from_numpy(mean), std=torch.from_numpy(std), release=release,
                            target=TARGET_SCORE, seed=seed, epochs=ran,
                            slurm_job_id=os.environ.get('SLURM_JOB_ID')), checkpoint_dir / f'{release}_t1.pt')
        yhat = predictions(model, arrays, test_idx, y, mean, std, device)
        baseline = np.full(len(test_idx), y[train_idx].mean(), dtype=np.float32)

        selection.append({
            'test_release': release, 'outer_fold': outer_fold,
            'inner_train_releases': ','.join(r for r in RELEASES if r in releases[tr]),
            'validation_releases': ','.join(r for r in RELEASES if r in validation_releases),
            'inner_train_size': len(tr), 'validation_size': len(va), 'validation_seed': SEED + 1,
            'best_epoch': best_epoch, 'validation_epochs_run': last_epoch, 'best_validation_mse': best_mse,
            'final_train_size': len(train_idx), 'final_seed': seed, 'final_epochs': epochs})
        fold_rows.append({'release': release, 'n': len(test_idx), 'selected_epochs': epochs,
                          **metrics(y[test_idx], yhat),
                          **{f'baseline_{k2}': v for k2, v in metrics(y[test_idx], baseline).items()}})
        for i, p, b in zip(test_idx, yhat, baseline):
            pred_rows.append({'subject_id': people.subject_id.iat[i], 'release': release,
                              'actual_score': float(y[i]), 'predicted_score': float(p),
                              'baseline_prediction': float(b)})
        print(f'{release} | epochs={epochs} | R2={fold_rows[-1]["r2"]:.4f}', flush=True)

    preds = pd.DataFrame(pred_rows)
    require(len(preds) == len(people) and preds.subject_id.is_unique
            and set(preds.subject_id) == set(people.subject_id), 'Held-out prediction coverage is incomplete')
    require([r['release'] for r in fold_rows] == list(RELEASES), 'Missing outer release results')
    require(history and len({h['run_name'] for h in history}) == 2 * len(RELEASES), 'Unexpected training histories')
    return preds, pd.DataFrame(fold_rows), pd.DataFrame(selection), pd.DataFrame(history)


def input_arguments(parser):
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--release-mapping', type=Path, required=True,
                        help='CSV with subject_id and release (paired preprocessing roster is accepted)')
    parser.add_argument('--clinical-scores', type=Path, required=True,
                        help='CSV with subject_id (or participant_id) and internalizing')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')


def parser_for(description, features):
    parser = argparse.ArgumentParser(description=description)
    input_arguments(parser)
    parser.add_argument('--feature-type', choices=features, default=os.environ.get('FEATURE_TYPE'),
                        required='FEATURE_TYPE' not in os.environ)
    return parser


def cache_info(cache_dir, condition):
    files = list(cache_dir.glob(f'{condition}_mean_*.json'))
    require(len(files) == 1, f'Expected one {condition} mean cache in {cache_dir}')
    info = json.loads(files[0].read_text())
    return files[0].with_suffix('.npy'), info


def load_participants(args):
    """Align the participant mapping and clinical scores to the frozen cache order."""
    global RELEASES
    _, rest = cache_info(args.cache_dir, 'rest')
    _, movie = cache_info(args.cache_dir, 'movie')
    ids = rest['subjects']
    require(ids and len(set(ids)) == len(ids) and movie['subjects'] == ids, 'Invalid or unequal cache rosters')
    people = pd.read_csv(args.release_mapping, dtype=str)
    require(people.subject_id.notna().all() and people.subject_id.is_unique, 'Invalid participant mapping')
    people = people.set_index('subject_id').loc[ids].reset_index()
    require(people.release.notna().all(), 'Missing release mapping')
    RELEASES = tuple(sorted(people.release.unique(), key=lambda r: (int(r[1:]) if r.startswith('R') and r[1:].isdigit() else float('inf'), r)))
    require(len(RELEASES) >= 4 and people.release.value_counts().ge(2).all(),
            'The cyclic two-release validation requires at least four releases and two held-out records per release')
    scores = pd.read_csv(args.clinical_scores, dtype={'subject_id': str, 'participant_id': str},
                         float_precision='round_trip')
    if 'subject_id' not in scores:
        scores = scores.rename(columns={'participant_id': 'subject_id'})
    scores = scores[scores.subject_id.isin(ids)].set_index('subject_id', verify_integrity=True).loc[ids]
    if 'release' in scores:
        require(np.array_equal(scores.release, people.release), 'Clinical release alignment')
    people[TARGET_SCORE] = pd.to_numeric(scores[TARGET_SCORE], errors='raise').to_numpy(float)
    require(np.isfinite(people[TARGET_SCORE]).all(), 'Missing or invalid internalizing scores')
    return people


def prepare_cache(people, condition, cache_dir):
    path, info = cache_info(cache_dir, condition)
    require(info.get('subjects') == people.subject_id.tolist(), 'Cache participant order')
    require(info.get('shape') == [len(people), *TOKEN_SHAPE], 'Cache metadata shape')
    require(info.get('dtype') == 'float32', 'Cache metadata dtype')
    require(info.get('model_id') == BASE_MODEL_ID and info.get('model_revision') == BASE_MODEL_REVISION,
            'Frozen REVE-Base checkpoint mismatch')
    require(info.get('extraction_version') == FROZEN_EXTRACTION, 'Expected frozen extraction')
    require(not any(k in info for k in ('fine_tuned_checkpoint_sha256', 'split_sha256')),
            'Expected a cache without supervised backbone fine-tuning')
    array = np.load(path, allow_pickle=False, mmap_mode='r')
    require(array.shape == (len(people), *TOKEN_SHAPE) and array.dtype == np.float32,
            'Invalid mean cache array')
    return array, dict(condition=condition, array=str(path), model_id=BASE_MODEL_ID,
                       model_revision=BASE_MODEL_REVISION, shape=list(array.shape))


def runtime(device):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    torch.set_num_interop_threads(1)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    device = torch.device(device)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA is unavailable')
    return device


def normalizer_scope(indices, mean, std):
    require(np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(),
            'Invalid training normalization')
    return dict(participants=len(indices))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def train(args, people, conditions, architecture, checkpoints=False):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    device = runtime(args.device)
    loaded = [prepare_cache(people, condition, args.cache_dir) for condition in conditions]
    arrays = [array for array, _ in loaded]
    preds, per_release, selection, history = run_loro(people, arrays, device, out if checkpoints else None)
    aligned = people.set_index('subject_id').loc[preds.subject_id]
    require(np.array_equal(aligned.release, preds.release)
            and np.array_equal(aligned[TARGET_SCORE].to_numpy(np.float32).astype(float), preds.actual_score)
            and np.isfinite(preds.predicted_score).all(), 'Held-out prediction alignment')
    overall = metrics(preds.actual_score, preds.predicted_score)
    baseline = metrics(preds.actual_score, preds.baseline_prediction)
    preds.to_csv(out / 'predictions.csv', index=False)
    per_release.to_csv(out / 'per_release_metrics.csv', index=False)
    selection.to_csv(out / 'epoch_selection.csv', index=False)
    history.to_csv(out / 'training_history.csv', index=False)
    write_json(out / 'metrics.json', dict(feature_type=args.feature_type, target=TARGET_SCORE,
               n=len(preds), model=overall, training_mean_baseline=baseline,
               selected_epochs=selection.final_epochs.tolist(), complete=True))
    write_json(out / 'feature_manifest.json', dict(conditions=[meta for _, meta in loaded],
               participants_per_release=people.release.value_counts().to_dict(), target_column=TARGET_SCORE))
    write_json(out / 'config.json', dict(feature_type=args.feature_type, conditions=conditions, target_score=TARGET_SCORE,
               participants=len(people), releases=list(RELEASES), architecture=architecture,
               token_shape=list(TOKEN_SHAPE), token_dim=TOKEN_DIM, dropout=DROPOUT, loss='MSELoss',
               optimizer='AdamW', learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, batch_size=BATCH_SIZE,
               max_epochs=MAX_EPOCHS, patience=PATIENCE, seed=SEED, epoch_selection=EPOCH_SELECTION,
               foundation_model=BASE_MODEL_ID, foundation_model_revision=BASE_MODEL_REVISION,
               checkpoints_retained=checkpoints, device=str(device), torch_version=torch.__version__))
    print(f'POOLED: {overall}\nBASELINE: {baseline}', flush=True)


def main():
    parser = parser_for(__doc__, FEATURES)
    args = parser.parse_args()
    people = load_participants(args)
    train(args, people, FEATURES[args.feature_type], 'TokenFCN')


if __name__ == '__main__':
    main()
