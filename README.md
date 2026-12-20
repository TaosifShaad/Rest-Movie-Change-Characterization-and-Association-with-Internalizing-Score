# Rest–Movie Change Characterization and Association with Internalizing Score

## Research Overview

This repository implements a computational EEG research pipeline using the Healthy Brain Network (HBN) dataset. The study examines brain representations during eyes-open Rest and naturalistic Movie viewing and investigates their relationship with internalizing scores. The pipeline combines conventional spectral analysis with frozen REVE-Base EEG foundation-model embeddings.

## Research Objective

The study investigates whether context-specific and cross-context changes in EEG representations carry physiological, demographic and clinically relevant information. Representation characterization evaluates the accessibility, repeatability and structure of these features. Internalizing prediction tests their utility under release-held-out evaluation.

## Dataset

The reported study uses a matched cohort of 1,002 HBN participants across 11 releases, with paired eyes-open Rest and *The Present* Movie recordings. The analysis uses 128 EEG electrodes and accepted four-second windows in both conditions. Age, recorded Gender and internalizing scores are required for the relevant downstream analyses.

Obtain the HBN EEG recordings and associated metadata through the appropriate dataset access process. The software expects the HBN Foundation Challenge BDF layout and task events described in the [preprocessing documentation](preprocessing/README.md). Define the clinically eligible cohort through paired recording eligibility and the required metadata.

P1 recordings require authorized, recording-specific scientific-review decisions supplied as an external input. Recordings requiring P1 review remain ineligible until approved. The repository contains source code and configuration; participant-level research data, review decisions, trained models, generated results and figures are separate local inputs and outputs.

## Methodology

1. **EEG preprocessing.** Task extraction, channel quality assessment, ICA-based artifact correction, interpolation, average referencing and window screening produce paired analysis-ready EEG and an inclusion manifest.
2. **Frozen REVE-Base embedding extraction.** Accepted windows are resampled and normalized before frozen REVE-Base inference. Each window yields a 128 × 4 × 512 electrode–time–feature tensor. Condition means provide the participant-level embedding caches.
3. **Conventional spectral analysis.** Welch PSD estimates absolute and relative delta, theta, alpha and beta power. Paired Rest-to-Movie effects are assessed with permutation testing, bootstrap intervals and multiple-testing correction. The window-level spectra also support characterization.
4. **Representation characterization.** Spectral accessibility, repeatability, demographic information and PCA geometry are evaluated for frozen and trained EEG representations.
5. **Internalizing score prediction.** FCN and learned late-fusion models predict the continuous score using nested release-held-out validation.

## Repository Structure

| Directory | Purpose |
|---|---|
| [preprocessing/](preprocessing/README.md) | Clean continuous EEG and select eligible windows and participants |
| [embedding_extraction/](embedding_extraction/README.md) | Extract frozen REVE-Base embeddings and build caches |
| [spectral_analysis/](spectral_analysis/README.md) | Extract spectral features and analyze paired changes |
| [representation_characterization/](representation_characterization/README.md) | Run C1–C4 characterization experiments |
| [internalizing_prediction/](internalizing_prediction/README.md) | Train and evaluate M1–M3 and the demographic FCN |

Each stage provides its own dependencies and execution instructions, including Slurm wrappers where applicable.

## Installation

Use Python 3.11 and an isolated environment. Install the dependencies for the stages you intend to run. The GPU stages require a compatible CUDA-enabled PyTorch installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r preprocessing/requirements.txt \
    -r embedding_extraction/requirements.txt \
    -r spectral_analysis/requirements.txt \
    -r representation_characterization/requirements.txt \
    -r internalizing_prediction/requirements.txt
```

Obtain the REVE-Base checkpoint and electrode-coordinate bank separately at the pinned revisions specified in the [embedding extraction documentation](embedding_extraction/README.md). Follow the upstream terms of use.

## Execution Workflow

1. Prepare the HBN recordings, participant metadata and authorized P1 review decisions. Run preprocessing to generate the continuous EEG exports, inclusion manifest and paired eligibility roster.
2. Define the clinically eligible cohort where required. Run embedding extraction using the selected participant roster and then run its CPU cache-construction mode with the same participant selection.
3. Extract spectral features using the accepted preprocessing windows and run paired spectral analysis.
4. Prepare representations from the embedding caches, spectral archives and participant metadata. Run C4 to generate the PCA artifacts, C1 and C3 to use them, and C2 using the window embeddings and split-half inputs.
5. For internalizing prediction, train M1 and M2 for the four representations and the demographic-only FCN. Train M3 after the corresponding M1 run completes.
6. To characterize learned representations, use the relevant trained FCN checkpoints with the preparation stage and repeat the applicable C1–C4 analyses.

Follow each stage's README for exact commands, inputs, outputs and Slurm submission. Use private output directories for generated EEG, features, checkpoints, predictions and results.

## Representation Characterization

The four primary EEG representations are:

| Representation | Construction |
|---|---|
| Rest | EEG features from eyes-open Rest |
| Movie | EEG features during naturalistic Movie viewing |
| Rest + Movie | Concatenated Rest and Movie features |
| Rest + Change | Concatenated Rest features and signed Movie-minus-Rest features |

Frozen-backbone characterization averages the electrodes and retains four temporal patches. Learned FCN representations apply a shared trainable projection and electrode pooling before constructing the condition differences.

The characterization stage comprises four experiments:

- **C1 — Physiological information accessibility:** spectral associations and held-out spectral decoding.
- **C2 — Within-recording repeatability:** disjoint split halves, correlations, absolute-agreement ICC and centered cosine similarity.
- **C3 — Demographic information accessibility:** age regression and recorded-Gender classification under release-held-out validation.
- **C4 — Representational structure:** PCA captured variation and cross-release subspace reproducibility.

Learned analyses use the relevant release-specific trained FCN checkpoints and their training-fold normalization parameters.

## Internalizing Score Prediction

| Model | Description |
|---|---|
| M1 — EEG-only FCN | Learns the EEG projection and regression head using frozen REVE-Base condition means. |
| M2 — EEG-demographic interaction FCN | Adds age, recorded Gender and their interactions with EEG features. |
| M3 — Learned late fusion | Combines M1 and an internal demographic Ridge component using a convex weight estimated on separate calibration releases. |
| Demographic-only FCN | Predicts the score from age and recorded Gender. |

All prediction experiments preserve release-held-out testing and training-fold preprocessing. The model scripts generate pooled and per-release performance metrics and the private outputs required for downstream analysis.

The standalone implementation has undergone lightweight syntax, interface and synthetic checks. Full-cohort real-data validation and numerical reproduction of the reported study remain pending.
