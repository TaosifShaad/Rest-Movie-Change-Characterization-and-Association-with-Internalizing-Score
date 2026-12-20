# Conventional EEG spectral analysis

## Purpose

Calculate electrode-level and global spectral features for accepted eyes-open Rest and The Present Movie EEG. Estimate paired population changes and retain the channel-level spectra required for representation characterization.

## Installation and inputs

Use Python 3.11 and install `requirements.txt` in a virtual environment.

The preprocessing output directory supplies:

- `model_input_manifest.csv` with accepted window IDs, condition, release, original and cleaned time coordinates, sample bounds and paired eligibility.
- `paired_eligible_participants.csv` with subject IDs and accepted window counts.
- `task_intervals.csv` with original event times and cleaned task sample bounds.
- `records/<subject_id>/{rest,movie}_final_raw.fif` with continuous, average-referenced 128-channel EEG at 100 Hz and BAD annotations.

The shared preprocessing segment helper validates every window against Rest block boundaries and BAD intervals. Each participant must have at least five accepted four-second windows per condition. The primary condition comparison also requires a Movie event duration within 0.5 seconds of 203.06 seconds, and a FIF duration within 0.02 seconds of the event duration. Spectra from valid but timing-atypical paired participants are retained for representation characterization and a separately reported condition-level sensitivity analysis.

## Spectral methodology

Welch power spectral density uses 200-sample Hann segments (2 seconds), 100-sample overlap, constant detrending, and density scaling at 100 Hz. Frequencies are resolved at 0.5 Hz. Power is the bin sum multiplied by 0.5 Hz (V²).

| Band | Frequency range (Hz) |
|---|---|
| Delta | [1, 4) |
| Theta | [4, 8) |
| Alpha | [8, 13) |
| Beta | [13, 30) |

Relative power is each electrode's band power divided by its total power in [1, 30) Hz. Global absolute features are log10 of the electrode-mean absolute power within each window. Global relative features are the mean of the electrode-specific relative powers. Participant condition levels are arithmetic means across the accepted windows. Movie minus Rest is a log10 power ratio for absolute features and a difference in proportions for relative features.

Window-level electrode spectra and geometric region labels are retained for representation characterization. Region assignment uses head-frame coordinates in centimetres with the following ordered criteria: z < 0 excluded from regional means; y > 4 frontal; y ≤ −7 occipital; x ≤ −6.5 left temporal; x ≥ 6.5 right temporal; y ≥ −2 central; remaining dorsal electrodes parietal. All 128 electrodes contribute to global features.

## Statistical analysis

The eight primary endpoints are participant-level Movie minus Rest differences. Secondary endpoints are centred log-ratio changes of relative composition and changes in log window-level sample SD. The analysis reports condition levels, changes, absolute changes, paired Cohen's dz (mean difference divided by sample SD of differences), median, sample SD and proportions with positive and negative differences.

Two-sided paired sign-flip permutation tests use 9,999 permutations and the same sign matrix within each feature family. Wilcoxon signed-rank p-values are also reported. Holm correction is applied separately within the eight primary and twelve secondary sign-flip tests. The participant bootstrap uses 2,000 draws for differences, 200 for condition levels and 500 for release-specific estimates, with percentile 95% confidence intervals for means. The random seed is 20261209. The release table includes descriptive fixed-effect heterogeneity (I²).

Optional `--metadata` supplies recorded sex, age and release, with ICA bad-channel counts from the standalone `--recordings` table or the metadata table's condition-specific count columns. The centred OLS design includes age, centred age squared, recorded sex, release, log window counts, ICA bad-channel counts and fraction of Rest duration accepted. Adjusted intercept uncertainty uses HC3 standard errors. No clinical outcome values are required.

## Execution

From this directory:

```bash
python extract_spectral_features.py \
    --preprocessing-dir /path/to/preprocessing_output \
    --output-dir /path/to/spectral_features

python analyze_spectral_changes.py \
    --features-dir /path/to/spectral_features \
    --paired-csv /path/to/preprocessing_output/paired_eligible_participants.csv \
    --output-dir /path/to/spectral_changes
```

Use `--participant ID1 ID2` or `--participants-file participants.csv` for subset selection. The same selection should be used for both stages. The extraction script also accepts `--manifest`, `--paired-csv`, `--records-dir` and `--task-intervals`. The analysis script accepts `--manifest` (default is beside the paired roster). For adjusted estimates add `--metadata /path/to/participant_metadata.tsv --recordings /path/to/preprocessing_output/recordings.csv`.

For CPU cluster execution:

```bash
MODE=extract sbatch run_spectral_analysis.slurm \
    --preprocessing-dir /path/to/preprocessing_output \
    --output-dir /path/to/spectral_features
MODE=analyze sbatch run_spectral_analysis.slurm \
    --features-dir /path/to/spectral_features \
    --paired-csv /path/to/preprocessing_output/paired_eligible_participants.csv \
    --output-dir /path/to/spectral_changes
```

Run analysis after extraction completes. Set PYTHON to the installed environment interpreter and submit from this directory, or set CODE_DIR to its absolute path. Extraction can be sharded using `--task-id` and `--n-tasks` with unique task indices starting at zero. Existing participant archives are protected against replacement.

## Expected outputs

- One compressed NPZ per participant: `rest_bp`, `movie_bp`, `rest_rel`, `movie_rel` (windows × 128 × 4, float32); condition-level window PSDs averaged across electrodes; frequency bins, electrode names, region labels, accepted start samples, window IDs and block numbers.
- `paired_spectral_features.csv`: participant levels, changes, fluctuation and compositional features with a Movie timing eligibility flag.
- `window_level_rest_movie.csv.gz`: window features and identifiers.
- `paired_effects.csv`: primary, secondary and condition-level statistics for timing-eligible paired participants.
- `release_effects.csv`: aggregate release estimates and heterogeneity.
- `cohort_sensitivity.csv`: aggregate comparison of timing-eligible and all paired participants.

Participant-level NPZ and CSV files are research data and require appropriate access controls.
