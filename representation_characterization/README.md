# REVE-Base representation characterization

Characterize physiological information accessibility (C1), within-recording repeatability (C2), demographic information accessibility (C3), and representation geometry (C4) using frozen REVE-Base embeddings.

## Inputs and environment

Use Python 3.11 and install `pip install -r requirements.txt`. The preprocessing directory must contain `paired_eligible_participants.csv`, `model_input_manifest.csv`, `recordings.csv`, and continuous EEG exports in `records/<subject>/<condition>_final_raw.fif` (used for the C1 electrode figure). Use the extraction stage's Rest/Movie mean NPY caches and corresponding JSON metadata, the spectral stage's per-participant NPZ files, and a combined demographic CSV or TSV with subject_id (or participant_id), release (or release_number), age in years, and sex (the recorded Gender field, F=0/M=1). All participants must be paired eligible. The optional release mapping CSV has subject_id and release; an optional selection CSV has subject_id. At least three releases, sufficient complete records for rank-10 PCA and adjusted regression, and both Gender categories in training folds are needed.

Technical nuisance covariates are accepted-window counts, recording durations and final combined bad-channel counts for each condition. The preprocessing recording channel lists provide the counts; use `--quality-metadata` with the original exact counts (`n_rest_final_combined_bad_channels`, `n_movie_final_combined_bad_channels`) if supplied separately. C2 additionally requires the window-level embedding NPZ archives in extractor format.

Each frozen condition representation is the mean over accepted four-second windows, followed by uniform electrode pooling of 128 × 4 × 512 tokens, giving 2,048 features. Define Change = Movie − Rest, Rest+Movie = concatenation of Rest and Movie, and Rest+Change = concatenation of Rest and Change (4,096 features).

Learned analyses use the trained M1 Rest+Change TokenFCN checkpoints from the prediction stage. Supply `--encoder rest_change=/data/internalizing_runs/m1/rest_change` to evaluate the common encoder's five views. The optional independently trained Change and pre-projection sensitivity analyses require separately supplied compatible checkpoints (`--encoder change=...` and `--encoder rest_prechange=...`). Each directory contains one `R*_t1.pt` for each release, with model weights, release, target, mean and std. Use the original training cohort for these checkpoints. The script checks normalization against the outer training participants and uses the frozen 512→64 projection, ReLU and electrode pooling (256 features per condition). The head is reused for split-half prediction reliability. Omitting the encoder arguments runs the frozen-backbone analyses.

## Execution

From this directory, set paths to your local input and output directories. Use fresh output directories.

```bash
python prepare_representations.py --preprocessing-dir /data/preprocessing \
  --cache-dir /data/cache_base --spectral-dir /data/spectral_features \
  --demographics /data/demographics.tsv --window-archives /data/embeddings \
  --output-dir /data/characterization/prepared --split-dir /data/characterization/halves

python c4_representational_structure.py --prepared-dir /data/characterization/prepared \
  --output-dir /data/characterization/c4
python c1_spectral_information.py --prepared-dir /data/characterization/prepared \
  --geometry-dir /data/characterization/c4 --preprocessing-dir /data/preprocessing \
  --output-dir /data/characterization/c1
python c2_repeatability.py --prepared-dir /data/characterization/prepared \
  --split-dir /data/characterization/halves --output-dir /data/characterization/c2
python c3_demographic_information.py --prepared-dir /data/characterization/prepared \
  --geometry-dir /data/characterization/c4 --output-dir /data/characterization/c3
```

C1 and C3 can omit --geometry-dir to build their own C4 geometry. For Slurm replace `python <script>.py` with `sbatch --account=<account> run_characterization.slurm <prepare|c1|c2|c3|c4>` and pass the same arguments. Run from this directory or set CHARACTERIZATION_DIR; activate the Python environment first or set PYTHON_EXEC. Adjust wall time and memory for cohort size.

## Scientific methods and results

- **C1** uses matched accepted-window Welch spectral archives (delta 1–4, theta 4–8, alpha 8–13, beta 13–30 Hz). Absolute power is mean window log10 electrode-mean bandpower and relative power is the mean per-electrode fraction of 1–30 Hz. Analyze global, regional and electrode-level features, and Movie minus Rest. Nested regression compares unadjusted, age/Gender and fully adjusted models; adjusted partial R², F tests and confidence intervals accompany held-out decoding. Ridge penalties are selected using nested leave-one-release-out validation for backbone representations; learned probes use fixed penalties. Benjamini–Hochberg controls multiplicity within specified families. Outputs include spectral associations, regional/electrode associations, PC associations, decoding metrics, and timing influence diagnostics.
- **C2** selects nonoverlapping windows, requires at least two per half per condition, and constructs ten deterministic stratified splits plus matched counts and temporal halves. Reports ICC(A,1), Pearson and Spearman correlations, feature variation, within/between and centered cosine similarity, identification accuracy, release-specific metrics, and within-release paired bootstrap intervals. Learned coordinates are compared within outer folds, including shared training PCA for halves. Outputs include feature and representation reliability tables, matched/temporal sensitivity, low-rank reliability and figures.
- **C3** uses age regression and recorded-Gender classification, with nested release-held-out Ridge and logistic probes, including demographic associations adjusted for technical covariates and release. Reports age R², MAE and related regression metrics; ROC-AUC, accuracy, balanced accuracy, F1 and related classification metrics.
- **C4** fits standardized and centered PCA using training releases only, with ranks 10, 20 and 40. Reports descriptive variance and effective dimension, held-out reconstruction and captured variation, and principal angles/subspace overlap in original feature units, including disjoint odd/even release groups. Learned axes are fold-local.

The deterministic split seed uses a participant/condition hash solely to derive independent random streams. The protocol file specifies seed 943, 2,000 bootstrap draws, penalty grids, multiplicity families and sensitivity settings. Output tables and PNG/PDF plots are written to the requested directories. Prepared participant rosters, archives, individual predictions, split assignments and PCA score arrays contain participant-level information and should be kept private.
