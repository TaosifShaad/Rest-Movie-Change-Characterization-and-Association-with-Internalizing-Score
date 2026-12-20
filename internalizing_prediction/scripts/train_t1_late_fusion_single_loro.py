"""Learned late fusion for single-condition frozen EEG representations."""
import numpy as np
import train_t1_loro as B
import train_t1_late_fusion_loro as L
from train_t1_loro import require, normalizer_scope


def calibrate(arrays, people, outer, history, device='cuda'):
    labels = people.release.to_numpy()
    selection, val, training, cal, held = L.split(labels, outer)
    y = people.internalizing.to_numpy(np.float32)
    select_y, refit_y = np.full_like(y, np.nan), np.full_like(y, np.nan)
    select_idx = np.r_[selection, val]
    select_y[select_idx], refit_y[training] = y[select_idx], y[training]
    for masked in (select_y, refit_y):
        require(np.isnan(masked[np.r_[cal, held]]).all(), 'Calibration or outer labels reached EEG fitting')
    mean, std = B.token_normalizer(arrays, selection)
    select_norm = normalizer_scope(selection, mean, std)
    _, epoch, mse, ran = B.fit_model(arrays, select_y, selection, mean, std, device, B.SEED+1,
                                    val_idx=val, epochs=B.MAX_EPOCHS,
                                    run_name=f'{outer}_selection', history=history)
    mean, std = B.token_normalizer(arrays, training)
    seed = B.SEED + 101 + B.RELEASES.index(outer)
    model, _, _, refit_ran = B.fit_model(arrays, refit_y, training, mean, std, device, seed,
                                        epochs=epoch, run_name=f'{outer}_refit', history=history)
    require(refit_ran == epoch and model.head[0].in_features == 256
            and sum(p.numel() for p in model.parameters()) == 50337, 'Single EEG architecture or duration')
    pred = B.predictions(model, arrays, cal, np.full_like(y, np.nan), mean, std, device).astype(float)
    require(np.isfinite(pred).all() and np.isfinite(mse), 'Nonfinite calibration fit')
    record = dict(outer_release=outer, selection_epochs=ran, selected_epochs=epoch, selection_best_mse=mse,
                  selection_seed=B.SEED+1, refit_seed=seed, selection_norm=select_norm,
                  refit_norm=normalizer_scope(training, mean, std))
    for scope, subjects, idx in (
        ('training_releases', 'refit_subjects', training), ('calibration_releases', 'calibration_subjects', cal),
        ('temporary_fit_releases', 'selection_fit_subjects', selection),
        ('temporary_validation_releases', 'selection_validation_subjects', val),
    ):
        record[scope] = list(dict.fromkeys(labels[idx]))
        record[subjects] = people.subject_id.iloc[idx].tolist()
    return cal, pred, record


def main():
    parser = L.parser_for(('rest', 'movie'))
    args = parser.parse_args()
    L.train(args, calibrate)


if __name__ == '__main__':
    main()
