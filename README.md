# MSAD Radar Signal Deinterleaving Reproduction

This workspace contains a code reproduction of the paper
"A Radar Signal Deinterleaving Method Based on Multiscale With Attention Mechanism".

## What is included

- Paper-aligned experiment definitions for experiments 1 to 5
- PDW preprocessing with DDE-style 75-dimensional expansion
- GAF-based pulse descriptor graph generation
- Multiscale Laplacian-pyramid attention model
- Dataset generation for mixed and designated condition datasets
- Training and evaluation scripts
- Current evaluation reports for experiments 1 to 5

## Key files

- `experiment_configs.py`: experiment tables encoded as Python config
- `msad_pdw.py`: DDE preprocessing and semantic expansion
- `msad_gaf.py`: GASF/GADF conversion
- `msad_model.py`: multiscale attention model
- `msad_dataset.py`: simulation dataset builder
- `reproduce_msad.py`: dataset/config utility entrypoint
- `train_msad.py`: training and evaluation entrypoint
- `docs/paper_reproduction_notes.md`: paper reconstruction notes
- `docs/dde_alignment.md`: DDE alignment notes

## Environment

The code was developed and run in:

- Python environment: `E:\anaconda3\envs\tdc_env`
- PyTorch with CUDA on Windows

## Main commands

Generate all datasets:

```bash
python reproduce_msad.py generate --experiment all --output-root artifacts/datasets --seed 20260416
```

Train one experiment:

```bash
python train_msad.py --experiment experiment_1 --dataset-root artifacts/datasets --output-dir artifacts/checkpoints --epochs 6 --min-epochs 4 --early-stop-patience 4 --batch-size 1 --pulse-batch-size 128 --device cuda --cache-mixed-in-memory
```

Re-run evaluation only from a saved checkpoint:

```bash
python train_msad.py --experiment experiment_1 --dataset-root artifacts/datasets --output-dir artifacts/checkpoints --device cuda --batch-size 1 --pulse-batch-size 128 --eval-only --cache-mixed-in-memory
```

## Current test results

- `experiment_1`: accuracy `0.970000`
- `experiment_2`: accuracy `0.917125`
- `experiment_3`: accuracy `0.977375`
- `experiment_4`: accuracy `0.962625`
- `experiment_5`: accuracy `0.960875`

## Notes

- Generated datasets and model weights are intentionally excluded from version control.
- JSON evaluation reports under `artifacts/checkpoints/` are kept so the current results are visible in the repository.
