# Internalizing prediction

Predict the continuous internalizing score with frozen REVE-Base participant-level token means and leave-one-release-out (LORO) evaluation. The four representations are Rest, Movie, Rest + Movie and Rest + Change. Change is the signed Movie minus Rest difference **after** the shared token projection, ReLU and uniform electrode pooling.

## Models

| Model | Implementation | Input to regression head |
|---|---|---|
| M1 EEG-only FCN | `train_t1_loro.py` (Rest, Movie, Rest + Movie), `train_t1_change_loro.py` (Rest + Change) | 256 single / 512 paired |
| M2 EEG-demographic interaction FCN | `train_t1_m2_single_loro.py` (Rest, Movie), `train_t1_interactions_loro.py` (paired) | 770 single / 1,538 paired |
| M3 learned late fusion | `train_t1_late_fusion_single_loro.py` (Rest, Movie), `train_t1_late_fusion_loro.py` (paired) | Trained scalar EEG-only and demographic Ridge predictions |
| Demographic-only FCN | `train_t1_interactions_loro.py` | 2 demographic variables |

M1 and M2 project the final token axis from 512 to 64, apply ReLU, average the 128 electrodes, retain four temporal patches and regress through a 64–16–1 head. M2 concatenates EEG, age z-score, recorded Gender (F=0, M=1), age × EEG and centered Gender × EEG. Age scaling and Gender centering use the fitting partition only. The demographic-only FCN (two input variables, same head) is available through `train_t1_interactions_loro.py`.

All EEG models use the frozen REVE-Base revision `dc2a075c287bb2f6c04ee5875bd79535a0f7dba6`, training-only feature-wise token normalization, AdamW, MSE, learning rate and weight decay 0.001, batch size 32, dropout 0.20, a maximum of 100 epochs, early-stopping patience 15 and seed 42. Each outer release is held out. The next two cyclic releases select the epoch using validation loss. The final FCN is refit on all outer training releases for the selected epoch count.

M3 reuses M1 outer predictions and the B2 age/Gender Ridge predictions. Within each outer training set, the next two cyclic releases estimate the convex EEG weight, the following two releases select the calibration EEG epoch, and the remaining releases fit the temporary EEG estimator. The calibration EEG model is refit using all non-calibration outer training releases with the selected epoch count. B2 selects its Ridge alpha by nested release validation using the original 33-point grid from 0.01 to 1,000,000. The weight minimizes calibration MSE on the interval [0,1], then combines the held-out EEG and B2 predictions. Calibration and outer labels are excluded from calibration EEG and Ridge training.

## Required inputs and environment

Install Python 3.11 dependencies using `pip install -r requirements.txt`, with a compatible CUDA PyTorch environment for GPU training.

- Mean embedding caches from `../embedding_extraction/`: `rest_mean_N.npy`, `movie_mean_N.npy` and matching JSON metadata, all in a common cache directory. The arrays have shape N × 128 × 4 × 512, float32.
- Participant release mapping CSV with `subject_id,release`. The standalone preprocessing paired roster can supply these columns. Use the clinically eligible cohort when constructing the caches.
- Clinical CSV with `subject_id` (or `participant_id`) and `internalizing` in original score units, with one finite value per cached participant.
- For M2/M3 and the demographic FCN, a demographic CSV or TSV with `subject_id` (or `participant_id`), `release` (or `release_number`), `age` (years), and `sex` or `category` (F/M).
- For M3, the corresponding completed M1 run directory. M3 uses the internal B2 demographic Ridge component in `scripts/demographic_ridge.py`.

Cohort sizes and release rosters are derived from the supplied inputs. M1/M2 require at least four releases for cyclic validation, and M3 at least six for the additional calibration partition. Use sufficient participants in each nested Ridge fitting partition. Cache order defines the canonical participant order.

## Execution

Run from `internalizing_prediction/`. Set input paths to local files and directories, and use fresh output directories. GPU is the default device.

```bash
CACHE=/data/cache_base
MAP=/data/paired_eligible_participants.csv
CLINICAL=/data/clinical_scores.csv
DEMO=/data/demographics.tsv
OUT=/data/private/internalizing_runs

# M1
for rep in rest movie rest_movie rest_change; do
    script=train_t1_loro.py
    if [ "$rep" = rest_change ]; then script=train_t1_change_loro.py; fi
    python "scripts/$script" --feature-type "$rep" --cache-dir "$CACHE" \
        --release-mapping "$MAP" --clinical-scores "$CLINICAL" --output-dir "$OUT/m1/$rep"
done

# M2
for rep in rest movie rest_movie rest_change; do
    script=train_t1_interactions_loro.py
    if [ "$rep" = rest ] || [ "$rep" = movie ]; then script=train_t1_m2_single_loro.py; fi
    python "scripts/$script" --feature-type "${rep}_m2_interaction" --cache-dir "$CACHE" \
        --release-mapping "$MAP" --clinical-scores "$CLINICAL" --demographics "$DEMO" \
        --output-dir "$OUT/m2/$rep"
done

# M3, after M1 is complete
for rep in rest movie rest_movie rest_change; do
    script=train_t1_late_fusion_loro.py
    if [ "$rep" = rest ] || [ "$rep" = movie ]; then script=train_t1_late_fusion_single_loro.py; fi
    python "scripts/$script" --feature-type "$rep" --cache-dir "$CACHE" \
        --release-mapping "$MAP" --clinical-scores "$CLINICAL" --demographics "$DEMO" \
        --eeg-run "$OUT/m1/$rep" --output-dir "$OUT/m3/$rep"
done
```

The demographic FCN uses the paired M2 script with `--feature-type demographic_only_fcn` and the same cohort and metadata inputs.

For Slurm, use the corresponding wrapper with the same arguments, for example:

```bash
sbatch --account=<gpu-account> slurm/train_t1_loro.sbatch \
    --feature-type rest --cache-dir "$CACHE" --release-mapping "$MAP" \
    --clinical-scores "$CLINICAL" --output-dir "$OUT/m1/rest"
```

Activate the Python environment before submission or set PYTHON_EXEC. Adjust the GPU resource specification for the cluster. Set PREDICTION_DIR to this directory if submitting from elsewhere. Each representation is a separate job. M3 runs depend on the corresponding completed M1 run.

## Outputs

Each run produces pooled R², MSE, MAE and RMSE, per-release metrics, epoch-selection tables and training histories. M3 also produces fold weights, calibration metrics and schedules. Prediction CSVs, fitted checkpoints and demographic fitting records contain participant-level or trained-model information; keep run directories private.

The prediction and comparison scripts generate aggregate results for M1, M2 and M3 across the four representations and the demographic FCN baseline. Use the requested private output directories for these tables.

To consolidate new model runs, provide a CSV with `strategy,representation,directory` for the twelve EEG runs. Strategies are EEG-only, M2 and Learned fusion. Include the demographic FCN baseline with strategy `Reference` and representation `demographic_fcn`. Execute:

```bash
python scripts/compare_t1_late_fusion_single_loro.py --runs /data/run_locations.csv \
    --output-dir "$OUT/consolidated"
```

An optional complete comparison plan supplies `first_strategy,first_representation,second_strategy,second_representation,family,family_size` for tests using the original paired release and within-release participant bootstrap (2,000 draws, seed 943), exact release sign-flip test and Holm correction. Archived adjustment values can only be reproduced using their complete original testing families.
