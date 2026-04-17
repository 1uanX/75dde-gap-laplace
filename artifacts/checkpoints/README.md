# Smoke Training Output

Smoke training was verified with:

```bash
python train_msad.py --experiment experiment_1 --dataset-root artifacts/datasets --output-dir artifacts/checkpoints --epochs 1 --batch-size 1 --device cpu --limit-train-sequences 2 --limit-val-sequences 1
```

Produced artifact:

- `experiment_1_best.pt`: checkpoint from the smoke run above
