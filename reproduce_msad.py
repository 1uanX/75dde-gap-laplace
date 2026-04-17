from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_configs import DEFAULT_EXPERIMENTS
from msad_dataset import DatasetWriter, generate_experiment_datasets
from msad_gaf import GAFConverter
from msad_model import MSADNet
from msad_pdw import expand_pdw


def run_forward_demo(experiment_name: str, pulses: int = 12) -> None:
    experiment = DEFAULT_EXPERIMENTS[experiment_name]
    rng = np.random.default_rng(42)
    raw_pdw = rng.normal(size=(pulses, 5)).astype(np.float32)
    semantic = expand_pdw(raw_pdw)
    pdg = GAFConverter(method="gasf").transform(semantic)

    model = MSADNet(
        in_channels=pdg.shape[1],
        feature_channels=128,
        num_classes=experiment.num_classes,
    )
    tensor = torch.from_numpy(pdg).float()
    logits, attention = model(tensor, return_attention=True)

    print("experiment:", experiment_name)
    print("raw_pdw:", raw_pdw.shape)
    print("semantic:", semantic.shape)
    print("pdg:", tuple(pdg.shape))
    print("logits:", tuple(logits.shape))
    print("attention:", tuple(attention.shape))


def dump_experiment_summary(output_path: Path) -> None:
    payload = {name: spec.to_dict() for name, spec in DEFAULT_EXPERIMENTS.items()}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstructed MSAD reproduction entrypoint")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run a small end-to-end forward pass.")
    demo_parser.add_argument("--experiment", default="experiment_1", choices=DEFAULT_EXPERIMENTS.keys())

    generate_parser = subparsers.add_parser("generate", help="Generate datasets for one or all experiments.")
    generate_parser.add_argument("--experiment", default="all", choices=["all", *DEFAULT_EXPERIMENTS.keys()])
    generate_parser.add_argument("--output-root", default="artifacts/datasets")
    generate_parser.add_argument("--seed", type=int, default=20260416)

    summary_parser = subparsers.add_parser("summary", help="Export reconstructed configs.")
    summary_parser.add_argument("--output", default="artifacts/experiment_summary.json")

    args = parser.parse_args()

    if args.command == "demo":
        run_forward_demo(args.experiment)
        return

    if args.command == "generate":
        writer = DatasetWriter(Path(args.output_root))
        if args.experiment == "all":
            for index, (name, spec) in enumerate(DEFAULT_EXPERIMENTS.items()):
                generate_experiment_datasets(spec, writer, seed=args.seed + index * 100)
        else:
            generate_experiment_datasets(DEFAULT_EXPERIMENTS[args.experiment], writer, seed=args.seed)
        print(f"datasets written under {args.output_root}")
        return

    if args.command == "summary":
        dump_experiment_summary(Path(args.output))


if __name__ == "__main__":
    main()
