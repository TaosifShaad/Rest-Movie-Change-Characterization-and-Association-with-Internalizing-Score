# HBN EEG preprocessing

## 1. Overview

This pipeline prepares paired eyes-open Rest and The Present Movie EEG from HBN Foundation Challenge BDF recordings. It produces cleaned continuous 128-electrode EEG, a sample-indexed window inclusion manifest and participant eligibility tables.

High-priority recordings (P1) require scientific review decisions. P2 and P3 recordings use automated morphology and AutoReject consensus screening. The thresholds are specific to the supplied HBN recording format, montage and task design. Other datasets require independent methodological validation.

## 2. Installation

Use Python 3.11 and a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 3. Expected input data

```text
HBN_selected/
  R1/
    <participant_id>/
      eeg/
        <participant_id>_task-RestingState_eeg.bdf
        <participant_id>_task-RestingState_events.tsv
        <participant_id>_task-ThePresent_eeg.bdf
        <participant_id>_task-ThePresent_events.tsv
  R2/
  ...
```

EEG is supplied at 100 Hz with a 0.5–50 Hz analysis frequency range. Event TSV files contain `value` and `onset` columns. Each participant ID must be unique across releases.

## 4. Preprocessing workflow

1. Extract five 19–21 second eyes-open Rest blocks and the Movie stimulus interval. Keep original task coordinates and Rest concatenation boundaries. Remove Cz and retain E1–E128 with the `GSN-HydroCel-129` montage.
2. Detect channels using PyPREP detrending, flatness, robust amplitude deviation, correlation/dropout and RANSAC. A hard failure or two independent evidence families identify a bad electrode. Both condition-specific lists must satisfy the participant union limit of fewer than 26 electrodes.
3. Fit Extended Infomax ICA separately for each task using a temporary 1 Hz high-pass copy and average reference over usable electrodes. Allow two channel-noise adaptive refits followed by up to two combined-safeguard refits. Apply ICLabel artifact exclusions to the original analysis signal, interpolate bad electrodes and restore average reference. Reassess the participant channel union after ICA.
4. Assess structural integrity, amplitudes and local neighboring-electrode residuals. Assign P1, P2 or P3 by recording-level residual burden. Unresolved ICA safeguards and invalid QC prevent automatic acceptance.
5. Apply authorized review decisions for P1. For P2/P3, screen complete, non-overlapping four-second windows using morphology and recording-adaptive AutoReject. Both methods must retain a window, with zero BAD overlap and valid recording eligibility. AutoReject calibration requires at least 20 zero-BAD epochs. Accepted samples come from the cleaned continuous EEG.
6. Determine paired eligibility from at least five accepted windows (20 seconds) per condition. Export continuous EEG with exclusion-complement BAD annotations and sample-indexed window metadata.

The segment-aware helper supports arbitrary sample lengths and prevents requested segments from crossing Rest joins or overlapping positive-duration BAD annotations. It also preserves the separate task-aligned window grids.

## 5. Configuration settings

`CONFIG` in `preprocessing.py` holds HBN task, event, montage, channel and eligibility defaults. Detector and ICA parameters are defined near the top of their respective modules. The window screening module defines the AutoReject settings and explicit artifact criteria. The validated numerical screening rules require 100 Hz and four-second windows.

The command-line arguments allow input/output paths, event labels, task names, montage, ordered electrode names, participant selection and the scientific-review file to be configured. Use the same settings when reusing intermediate recordings. Study-specific participant exclusions can be supplied with `--exclude-participants-file` (one identifier per line, or CSV/TSV with `participant_id`). Clinical availability can be joined to the paired eligibility table for a particular downstream analysis.

## 6. P1 scientific review decisions

Provide a CSV with one `DISPOSITION` row per reviewed participant, release and condition, followed by ordered correction rows. `APPROVED`, `EXCLUDED` and `REVIEW_REQUIRED` are the available recording dispositions. `analysis_eligible` is `YES` for approved records and `NO` otherwise.

| Field group | Fields |
|---|---|
| Recording identity | `participant_id`, `release`, `condition` |
| Operation sequence | `operation_order` (starts at 0), `operation`, `recording_disposition`, `analysis_eligible` |
| Interpolation | `target_channels`, `expected_previous_channels` (semicolon-separated), `interpolation_method` (`spline`), `donor_policy` (`reinterpolate_union`) |
| Exclusions | `start_sample`, `stop_sample_exclusive`, `rest_block_ordinal`, `annotation_description` |
| Reviewed input | `expected_n_times`, `expected_sfreq_hz`, `expected_task_intervals` (JSON list of task bounds and event times), `expected_channel_order` (semicolon-separated) |
| Optional reviewed QC evidence | `expected_qc` (JSON object), `expected_ica_components`, `expected_excluded_components` |

Supported operations are `DISPOSITION`, `INTERPOLATE`, `REREFERENCE`, `ADD_BAD` and `EXCLUDE_WINDOW`. `INTERPOLATE` reconstructs both the specified new targets and their previously interpolated electrodes from measured donors. Include an explicit `REREFERENCE` operation afterward. The focal correction checks require four healthy measured neighbors out of the nearest six, with donor amplitude above 1,000 µV for at most 1% of samples and above 200 µV for at most 10%. At most ten previous electrodes, five new electrodes and twelve total interpolation targets are permitted. Unaffected measured-electrode differences are checked against a 0.01 µV tolerance. `ADD_BAD` uses integer half-open sample bounds and a description beginning with `BAD`. Rejected Rest blocks include their block ordinal. `EXCLUDE_WINDOW` identifies an explicitly excluded task-aligned window by its sample bounds.

Approved operations require matching channel order, interpolation history, task geometry, sample count, sampling frequency and any supplied ICA and QC summaries. QC summary comparisons use relative tolerance `1e-5` and absolute tolerance `1e-6`. These consistency checks support replay of review decisions; scientific approval remains necessary. A changed review priority, incompatible input or missing P1 decision requires scientific review. Individual P1 decisions are external inputs and should be shared only with appropriate data-sharing permission. Supply an authorized file with `--review-decisions`. If omitted, P1 recordings without a review remain ineligible until reviewed.

## 7. Execution instructions

Run commands from `preprocessing/`.

```bash
python preprocessing.py --data-root /path/to/HBN_selected \
    --output-dir ./simplified_preprocessing --participant <participant_id>
```

Select several participants with `--participant ID1 ID2` or a text/CSV/TSV list with `--participants-file`. Full dataset processing requires explicit `--all-participants`. Supply `--review-decisions /path/to/decisions.csv` when authorized review decisions are available.

For stage-by-stage execution:

```bash
python preprocessing.py --stage clean --data-root /path/to/HBN_selected \
    --output-dir ./simplified_preprocessing --participants-file subset.txt
python preprocessing.py --stage screen --output-dir ./simplified_preprocessing \
    --participants-file subset.txt
python preprocessing.py --stage export --output-dir ./simplified_preprocessing \
    --participants-file subset.txt
```

`--reuse` validates and reuses compatible cleaning outputs. Screening and export consume the previous stages' metadata. Run ICA and AutoReject on computational resources appropriate to the dataset size. Use distinct output directories for independent concurrent runs.

## 8. Output files

| Output | Content |
|---|---|
| `cleaned_eeg/` | Condition-specific ICA-cleaned FIFs and approved P1 reviewed FIFs |
| `recordings.csv` | Recording status, channel history, ICA and residual QC summaries, priority and disposition |
| `task_intervals.csv` | Original task and cleaned sample coordinates |
| `model_input_manifest.csv` | Window coordinates, individual detector decisions, acceptance basis and exclusion reason |
| `final_participants.csv` | Accepted window counts and paired eligibility |
| `paired_eligible_participants.csv` | Paired participant roster |
| `records/` | Analysis-ready continuous EEG for conditions satisfying the minimum duration requirement |

Use rows with `final_analysis_action=ACCEPT` and `participant_paired_eligible=YES` for paired analysis. The continuous exports contain the same cleaned EEG samples, with the excluded complement marked by `BAD_final_analysis_excluded`. Load segments using `SegmentAwareEpochSelector`; intervals are half-open integer sample bounds.
