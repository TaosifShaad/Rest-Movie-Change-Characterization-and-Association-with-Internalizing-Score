# REVE-Base embedding extraction

## Purpose

Extract frozen REVE-Base spatial-temporal representations from accepted paired Rest and Movie EEG. Each four-second window yields 128 electrode tokens, four temporal patches and 512 features per token. Condition means are computed across accepted windows using float64 accumulation and stored as float32.

## Inputs and environment

The preprocessing output directory must contain:

- `model_input_manifest.csv` with unique window IDs, participant and condition, `final_analysis_action`, `participant_paired_eligible`, `positive_bad_overlap_sec`, sampling frequency and half-open sample bounds.
- `paired_eligible_participants.csv` with subject IDs and accepted window counts for each condition.
- `records/<subject_id>/{rest,movie}_final_raw.fif` with 128 ordered EGI electrodes, 100 Hz EEG, Rest joins and BAD exclusions.

The extractor uses the segment-aware helper in the sibling preprocessing directory. It resamples each valid continuous segment to 200 Hz with SciPy polyphase resampling and reflective padding before extracting 800-sample windows. It standardizes each electrode across all accepted windows of its condition, with a minimum standard deviation of 1e-12, and clips standardized values to ±15.

Obtain the EGI electrode-coordinate bank from the [REVE position bank repository](https://huggingface.co/brain-bzh/reve-positions/tree/befa5b57a455b77cf302daf610c2e9ed8140bace). From `embedding_extraction/`, download the pinned file before extraction:

```bash
curl -L --fail -o reve_positions_befa5b57.json \
    https://huggingface.co/brain-bzh/reve-positions/resolve/befa5b57a455b77cf302daf610c2e9ed8140bace/positions.json
```

Keep the downloaded bank locally. Use `--position-bank /path/to/positions.json` if it is stored elsewhere. The FIF head-coordinate positions must match the bank in geometry and metre scale after rigid rotation and translation (maximum residual 1e-6 m). Rest and Movie must have matching positions.

Use Python 3.11 and a CUDA-enabled PyTorch environment:

```bash
python -m pip install -r requirements.txt
```

The checkpoint is `brain-bzh/reve-base` at revision `dc2a075c287bb2f6c04ee5875bd79535a0f7dba6`. The Hugging Face cache must contain its config, model code and safetensors weights. The model is loaded with evaluation mode, all parameters frozen, and inference mode. The default is local cached checkpoint loading. To populate a new cache on a network-enabled compute system, use `--allow-download`; Transformers loads the specified model's Python code at the pinned revision. A CUDA GPU is required for extraction. Cache construction is CPU-only.

## Run extraction

From this directory:

```bash
python extract_reve_base_spatiotemporal.py extract \
    --preprocessing-dir /path/to/preprocessing_output \
    --checkpoint-cache /path/to/huggingface/hub \
    --output-dir /path/to/embeddings
```

Individual input paths can be overridden with `--manifest`, `--paired-csv`, and `--records-dir`. Select subjects with `--participant ID1 ID2` or `--participants-file list.txt` (one ID per line, or CSV with subject_id/participant_id). With no selection, the paired roster defines the cohort. For continued extraction, select the remaining participants; existing archives are protected from replacement.

## Slurm

Submit from this directory (or set CODE_DIR to its absolute path). Set PYTHON to the CUDA-enabled interpreter if needed. Pass the Python command's options to the wrapper.

```bash
MODE=extract sbatch --gres=gpu:1 extract_reve_base_spatiotemporal.slurm \
    --preprocessing-dir /path/to/preprocessing_output \
    --checkpoint-cache /path/to/huggingface/hub \
    --output-dir /path/to/embeddings
```

Choose the job time limit according to cohort size. For CPU cache construction:

```bash
MODE=cache sbatch extract_reve_base_spatiotemporal.slurm \
    --preprocessing-dir /path/to/preprocessing_output \
    --output-dir /path/to/embeddings \
    --cache-dir /path/to/cache_base
```

## Outputs and cache

Each participant archive is a compressed NPZ file with scalar subject/model metadata and the following arrays for both `rest` and `movie`:

| Key suffix | Shape | Type |
|---|---|---|
| `_embeddings` | (N_windows, 128, 4, 512) | float32 |
| `_window_ids` | (N_windows,) | Unicode strings |
| `_mean` | (128, 4, 512) | float32 |

The separate `cache` mode of the same script validates these archives and writes `rest_mean_N.npy`, `movie_mean_N.npy` and corresponding JSON metadata. N is the selected participant count. Each array has shape (N, 128, 4, 512), and JSON records its subject order, shape, dtype, source and model settings. Use the same selection for extraction and cache construction. By default the paired roster defines row order; specify `--release-mapping` with a participant-release CSV for an externally defined order. For 1,002 participants the filenames are `rest_mean_1002.npy` and `movie_mean_1002.npy`.

The fixed-size cache arrays provide condition representations for characterization and prediction. All generated archives and caches contain participant-level research data and require appropriate access controls.
