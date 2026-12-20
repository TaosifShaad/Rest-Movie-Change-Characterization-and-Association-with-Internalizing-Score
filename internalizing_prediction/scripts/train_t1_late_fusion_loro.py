"""Learned late fusion for paired frozen EEG representations."""
import numpy as np
import pandas as pd
import torch
import train_t1_loro as B
import demographics as P
import demographic_ridge as R
from train_t1_loro import require, normalizer_scope
VARIANTS = {'rest_movie': 'movie', 'rest_change': 'post'}
TOL = 1e-12


def split(labels,outer):
    outer_index=B.RELEASES.index(outer)
    rotate=[B.RELEASES[(outer_index+n)%len(B.RELEASES)] for n in range(1,len(B.RELEASES))]
    calibration=rotate[:2]
    validation=rotate[2:4]
    temporary=rotate[4:]
    training=rotate[2:]
    index=lambda r: np.flatnonzero(np.isin(labels,r))
    i,c,t,v,held=(index(r) for r in (temporary,calibration,training,validation,[outer]))
    require(len(set(labels[i]))==len(B.RELEASES)-5 and len(set(labels[t]))==len(B.RELEASES)-3 and len(set(labels[c]))==len(set(labels[v]))==2
            and not set(held)&set(np.r_[t,c]) and set(t)==set(np.r_[i,v]) and not set(i)&set(v)
            and not set(t)&set(c),'Invalid nested calibration scopes')
    return i,v,t,c,held


def combine(eeg,demo,w):
    require(0<=w<=1,'Invalid convex weight')
    return w*eeg+(1-w)*demo


def weight(eeg,demo,y):
    require(np.isfinite(np.column_stack((eeg,demo,y))).all(),'Nonfinite calibration values')
    delta=eeg-demo
    denom=float(delta@delta)
    numer=float(delta@(y-demo))
    unconstrained=None if denom<=TOL else numer/denom
    w=0. if unconstrained is None else float(np.clip(unconstrained,0,1))
    return dict(weight=w,unconstrained=unconstrained,numerator=numer,denominator=denom,
                denominator_tolerance=TOL,mse_eeg=B.metrics(y,eeg)['mse'],mse_demographic=B.metrics(y,demo)['mse'],
                mse_equal=B.metrics(y,combine(eeg,demo,.5))['mse'],mse_learned=B.metrics(y,combine(eeg,demo,w))['mse'])


def calibrate(stem,arrays,people,outer,history,device='cuda'):
    labels=people.release.to_numpy()
    inner,val,training,calibration,test=split(labels,outer)
    y=people.internalizing.to_numpy(np.float32)
    y_select=np.full_like(y,np.nan)
    y_select[np.r_[inner,val]]=y[np.r_[inner,val]]
    y_refit=np.full_like(y,np.nan)
    y_refit[training]=y[training]
    require(np.isnan(y_select[np.r_[calibration,test]]).all() and np.isnan(y_refit[np.r_[calibration,test]]).all(),
            'Calibration or outer labels reached the EEG model')
    B.TokenFCN=lambda _:P.FusionT1(VARIANTS[stem],False)
    mean,std=B.token_normalizer(arrays,inner)
    selection_norm=normalizer_scope(inner,mean,std)
    _,epoch,mse,n_epochs=B.fit_model(arrays,y_select,inner,mean,std,device,B.SEED+1,val_idx=val,
                                     epochs=B.MAX_EPOCHS,run_name=f'{outer}_selection',history=history)
    mean,std=B.token_normalizer(arrays,training)
    refit_norm=normalizer_scope(training,mean,std)
    seed=B.SEED+101+B.RELEASES.index(outer)
    model,_,_,ran=B.fit_model(arrays,y_refit,training,mean,std,device,seed,epochs=epoch,
                             run_name=f'{outer}_refit',history=history)
    require(ran==epoch and sum(p.numel() for p in model.parameters())==66721,'Refit architecture or duration')
    pred=B.predictions(model,arrays,calibration,np.full_like(y,np.nan),mean,std,device).astype(float)
    schedule=dict(outer_release=outer,training_releases=list(dict.fromkeys(labels[training])),
                  calibration_releases=list(dict.fromkeys(labels[calibration])),
                  temporary_fit_releases=list(dict.fromkeys(labels[inner])),
                  temporary_validation_releases=list(dict.fromkeys(labels[val])),
                  selection_epochs=n_epochs,selected_epochs=epoch,selection_best_mse=mse,
                  selection_seed=B.SEED+1,refit_seed=seed,selection_norm=selection_norm,refit_norm=refit_norm,
                  selection_fit_subjects=people.subject_id.iloc[inner].tolist(),
                  selection_validation_subjects=people.subject_id.iloc[val].tolist(),
                  refit_subjects=people.subject_id.iloc[training].tolist(),
                  calibration_subjects=people.subject_id.iloc[calibration].tolist())
    return calibration,pred,schedule


def outer_components(people, directory, feature, conditions):
    """Read the supplied M1 held-out predictions and check the outer fold schedule."""
    import json
    cfg = json.loads((directory / 'config.json').read_text())
    require(cfg['feature_type'] == feature and cfg['conditions'] == conditions
            and cfg['target_score'] == 'internalizing' and cfg['epoch_selection'] == B.EPOCH_SELECTION
            and cfg['architecture'] in ('TokenFCN', 'DifferenceT1',
                'shared_token_projection_relu_uniform_electrode_pooling_4_patch_fcn_64_16_1',
                'T1_shared_projection_pooled_signed_difference'), 'Expected EEG-only outer component')
    schedule = pd.read_csv(directory / 'epoch_selection.csv').set_index('test_release', verify_integrity=True)
    require(set(schedule.index) == set(B.RELEASES), 'Missing M1 outer folds')
    labels = people.release.to_numpy()
    for release in B.RELEASES:
        inner, val, train, test = P.scopes(labels, release)
        row = schedule.loc[release]
        require(set(row.inner_train_releases.split(',')) == set(labels[inner])
                and set(row.validation_releases.split(',')) == set(labels[val])
                and row.inner_train_size == len(inner) and row.validation_size == len(val)
                and row.final_train_size == len(train), 'M1 fold schedule differs')
    frame = pd.read_csv(directory / 'predictions.csv', float_precision='round_trip').set_index('subject_id', verify_integrity=True)
    require(set(frame.index) == set(people.subject_id), 'M1 participant roster differs')
    frame = frame.loc[people.subject_id]
    require(np.array_equal(frame.release, labels)
            and np.array_equal(frame.actual_score, people.internalizing.to_numpy(np.float32).astype(float))
            and np.isfinite(frame.predicted_score).all(), 'M1 target or release alignment')
    return frame


def parser_for(features):
    from pathlib import Path
    parser = B.parser_for(__doc__, features)
    parser.add_argument('--demographics', type=Path, required=True)
    parser.add_argument('--eeg-run', type=Path, required=True, help='M1 run directory for this representation')
    return parser


def train(args, calibrator):
    """Reuse outer EEG predictions; learn a convex weight on nested calibration releases."""
    people = B.load_participants(args)
    require(len(B.RELEASES) >= 6, 'Learned fusion requires at least six releases')
    feature = args.feature_type
    conditions = [feature] if feature in ('rest', 'movie') else ['rest', 'movie']
    frame = outer_components(people, args.eeg_run, feature, conditions)
    labels = people.release.to_numpy()
    y = people.internalizing.to_numpy(float)
    age, gender = P.read_demographics(people, args.demographics)
    device = B.runtime(args.device)
    arrays = [B.prepare_cache(people, condition, args.cache_dir)[0] for condition in conditions]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    histories, schedules, calibrations, weights, predictions, fits = [], [], [], [], [], {}
    for outer in B.RELEASES:
        inner, val, training, calibration, test = split(labels, outer)
        eeg_idx, eeg, schedule = calibrator(arrays, people, outer, histories, device)
        require(np.array_equal(eeg_idx, calibration), 'Calibration EEG participant alignment')
        demographic, cal_fit = R.ridge_predict((age, gender), labels, y, training, calibration,
                                                {outer, *labels[calibration]})
        outer_fit = np.flatnonzero(labels != outer)
        demographic_test, test_fit = R.ridge_predict((age, gender), labels, y, outer_fit, test, {outer})
        estimates = weight(eeg, demographic, y[calibration])
        schedules.append(schedule)
        weights.append(dict(outer_release=outer, **estimates))
        fits[outer] = dict(calibration=cal_fit, outer=test_fit)
        calibrations.extend(dict(outer_release=outer, subject_id=s, release=r, actual_score=float(a),
                                 eeg_prediction=float(e), demographic_prediction=float(d))
                            for s,r,a,e,d in zip(people.subject_id.iloc[calibration], labels[calibration],
                                                  y[calibration], eeg, demographic))
        merged = combine(frame.predicted_score.to_numpy()[test], demographic_test, estimates['weight'])
        predictions.extend(dict(subject_id=s, release=outer, actual_score=float(a), predicted_score=float(p),
                                eeg_weight=estimates['weight'])
                           for s,a,p in zip(people.subject_id.iloc[test], y[test], merged))
    table = pd.DataFrame(predictions)
    require(len(table) == len(people) and table.subject_id.is_unique
            and set(table.subject_id) == set(people.subject_id), 'Fusion OOF coverage')
    table.to_csv(out / 'predictions_learned.csv', index=False)
    pd.DataFrame(histories).to_csv(out / 'training_history.csv', index=False)
    pd.DataFrame(calibrations).to_csv(out / 'calibration_predictions.csv', index=False)
    pd.DataFrame(weights).to_csv(out / 'fusion_weights.csv', index=False)
    pd.DataFrame([dict(outer_release=s['outer_release'], selected_epochs=s['selected_epochs'],
                       validation_epochs=s['selection_epochs'], validation_seed=s['selection_seed'],
                       refit_seed=s['refit_seed']) for s in schedules]).to_csv(out / 'epoch_selection.csv', index=False)
    B.write_json(out / 'calibration_schedules.json', schedules)
    B.write_json(out / 'demographic_fits.json', fits)
    overall = B.metrics(table.actual_score, table.predicted_score)
    B.write_json(out / 'metrics.json', {'learned': overall})
    rows = [dict(release=release, n=len(group), **B.metrics(group.actual_score, group.predicted_score))
            for release, group in table.groupby('release', sort=False)]
    pd.DataFrame(rows).to_csv(out / 'per_release_metrics.csv', index=False)
    B.write_json(out / 'config.json', dict(feature_type=feature, target_score='internalizing',
                 eeg_run=str(args.eeg_run), ridge_script=str(R.__file__), conditions=conditions,
                 releases=list(B.RELEASES), participants=len(people), denominator_tolerance=TOL,
                 optimizer='AdamW', learning_rate=B.LEARNING_RATE, weight_decay=B.WEIGHT_DECAY,
                 batch_size=B.BATCH_SIZE, dropout=B.DROPOUT, max_epochs=B.MAX_EPOCHS, patience=B.PATIENCE))
    print(f'POOLED: {overall}', flush=True)


def main():
    parser = parser_for(tuple(VARIANTS))
    args = parser.parse_args()
    train(args, lambda arrays, people, outer, history, device:
          calibrate(args.feature_type, arrays, people, outer, history, device))


if __name__ == '__main__':
    main()
