from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiment_configs import DEFAULT_EXPERIMENTS
from msad_gaf import GAFConverter
from msad_model import MSADNet
from msad_pdw import expand_pdw


class PulseSequenceDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        gaf_method: str = "gasf",
        cache_in_memory: bool = False,
    ) -> None:
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.converter = GAFConverter(method=gaf_method)
        self.cached_pdgs: np.ndarray | None = None

        if cache_in_memory:
            sample = self.converter.transform(expand_pdw(self.features[0]))
            self.cached_pdgs = np.empty((len(self.features), *sample.shape), dtype=np.float16)
            self.cached_pdgs[0] = sample.astype(np.float16)
            for index in range(1, len(self.features)):
                semantic = expand_pdw(self.features[index])
                self.cached_pdgs[index] = self.converter.transform(semantic).astype(np.float16)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        labels = self.labels[index]
        if self.cached_pdgs is None:
            raw = self.features[index]
            semantic = expand_pdw(raw)
            pdg = self.converter.transform(semantic)
        else:
            pdg = self.cached_pdgs[index].astype(np.float32)
        return torch.from_numpy(pdg).float(), torch.from_numpy(labels).long()


def sequence_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    batch_size, steps, classes = logits.shape
    flat_logits = logits.reshape(batch_size * steps, classes)
    flat_labels = labels.reshape(batch_size * steps)
    return F.cross_entropy(flat_logits, flat_labels)


def sequence_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=-1)
    return float((predictions == labels).float().mean().item())


def confusion_from_logits(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    predictions = logits.argmax(dim=-1)
    flat_labels = labels.reshape(-1)
    flat_predictions = predictions.reshape(-1)
    indices = flat_labels * num_classes + flat_predictions
    return torch.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def metrics_from_confusion(confusion: torch.Tensor) -> dict[str, float]:
    confusion = confusion.to(torch.float64)
    true_positive = torch.diag(confusion)
    row_sum = confusion.sum(dim=1)
    col_sum = confusion.sum(dim=0)

    accuracy = float(true_positive.sum() / torch.clamp(confusion.sum(), min=1.0))

    recall_mask = row_sum > 0
    precision_mask = col_sum > 0
    iou_den = row_sum + col_sum - true_positive
    iou_mask = iou_den > 0

    mean_recall = float((true_positive[recall_mask] / row_sum[recall_mask]).mean()) if torch.any(recall_mask) else 0.0
    mean_precision = (
        float((true_positive[precision_mask] / col_sum[precision_mask]).mean()) if torch.any(precision_mask) else 0.0
    )
    mean_iou = float((true_positive[iou_mask] / iou_den[iou_mask]).mean()) if torch.any(iou_mask) else 0.0

    return {
        "accuracy": accuracy,
        "mean_recall": mean_recall,
        "mean_precision": mean_precision,
        "mean_iou": mean_iou,
    }


def load_split(dataset_path: Path, split_path: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    bundle = np.load(dataset_path)
    split_indices = np.array(json.loads(split_path.read_text(encoding="utf-8"))[split], dtype=np.int64)
    return bundle["features"][split_indices], bundle["labels"][split_indices]


def maybe_limit_split(
    features: np.ndarray,
    labels: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    if limit is None or limit <= 0 or limit >= len(features):
        return features, labels
    return features[:limit], labels[:limit]


def forward_sequence_logits(
    model: nn.Module,
    pdg: torch.Tensor,
    pulse_batch_size: int,
) -> torch.Tensor:
    batch_size, steps, channels, height, width = pdg.shape
    flat_inputs = pdg.view(batch_size * steps, channels, height, width)
    logits = []
    for start in range(0, flat_inputs.shape[0], pulse_batch_size):
        logits.append(model(flat_inputs[start : start + pulse_batch_size]))
    return torch.cat(logits, dim=0).view(batch_size, steps, -1)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    num_classes: int,
    pulse_batch_size: int,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_sequences = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    for pdg, labels in loader:
        pdg = pdg.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_size = pdg.shape[0]
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if device.type == "cuda"
            else nullcontext()
        )

        if training and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context:
                logits = forward_sequence_logits(model, pdg, pulse_batch_size=pulse_batch_size)
                loss = sequence_loss(logits, labels)
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.no_grad():
                with autocast_context:
                    logits = forward_sequence_logits(model, pdg, pulse_batch_size=pulse_batch_size)
                    loss = sequence_loss(logits, labels)

        total_loss += float(loss.item()) * batch_size
        total_sequences += batch_size
        confusion += confusion_from_logits(logits.detach().cpu(), labels.detach().cpu(), num_classes)

    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = total_loss / max(total_sequences, 1)
    return metrics


def load_npz_split(path: Path) -> tuple[np.ndarray, np.ndarray]:
    bundle = np.load(path)
    return bundle["features"], bundle["labels"]


def evaluate_conditions(
    model: nn.Module,
    dataset_root: Path,
    experiment_name: str,
    batch_size: int,
    gaf_method: str,
    device: torch.device,
    num_classes: int,
    pulse_batch_size: int,
    num_workers: int,
) -> dict[str, dict[str, float]]:
    condition_dir = dataset_root / experiment_name / "conditions"
    results: dict[str, dict[str, float]] = {}
    for path in sorted(condition_dir.glob("*.npz")):
        features, labels = load_npz_split(path)
        dataset = PulseSequenceDataset(features, labels, gaf_method=gaf_method, cache_in_memory=False)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )
        results[path.stem] = run_epoch(
            model=model,
            loader=loader,
            optimizer=None,
            device=device,
            num_classes=num_classes,
            pulse_batch_size=pulse_batch_size,
        )
    return results


def build_loaders_and_model(args: argparse.Namespace):
    experiment = DEFAULT_EXPERIMENTS[args.experiment]
    dataset_root = Path(args.dataset_root) / experiment.name
    dataset_path = dataset_root / "mixed_dataset.npz"
    split_path = dataset_root / "mixed_splits.json"

    train_features, train_labels = load_split(dataset_path, split_path, "train")
    val_features, val_labels = load_split(dataset_path, split_path, "val")
    test_features, test_labels = load_split(dataset_path, split_path, "test")

    train_features, train_labels = maybe_limit_split(
        train_features,
        train_labels,
        args.limit_train_sequences,
    )
    val_features, val_labels = maybe_limit_split(
        val_features,
        val_labels,
        args.limit_val_sequences,
    )
    test_features, test_labels = maybe_limit_split(
        test_features,
        test_labels,
        args.limit_test_sequences,
    )

    train_ds = PulseSequenceDataset(
        train_features,
        train_labels,
        gaf_method=args.gaf_method,
        cache_in_memory=args.cache_mixed_in_memory,
    )
    val_ds = PulseSequenceDataset(
        val_features,
        val_labels,
        gaf_method=args.gaf_method,
        cache_in_memory=args.cache_mixed_in_memory,
    )
    test_ds = PulseSequenceDataset(
        test_features,
        test_labels,
        gaf_method=args.gaf_method,
        cache_in_memory=args.cache_mixed_in_memory,
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    sample_pdg, _ = train_ds[0]
    model = MSADNet(
        in_channels=sample_pdg.shape[1],
        feature_channels=128,
        num_classes=experiment.num_classes,
    ).to(device)

    return experiment, device, model, train_loader, val_loader, test_loader


def run_evaluation_only(args: argparse.Namespace) -> None:
    experiment, device, model, _, _, test_loader = build_loaders_and_model(args)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(args.output_dir) / f"{experiment.name}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = run_epoch(
        model,
        test_loader,
        None,
        device,
        num_classes=experiment.num_classes,
        pulse_batch_size=args.pulse_batch_size,
    )
    condition_metrics = (
        evaluate_conditions(
            model=model,
            dataset_root=Path(args.dataset_root),
            experiment_name=experiment.name,
            batch_size=args.batch_size,
            gaf_method=args.gaf_method,
            device=device,
            num_classes=experiment.num_classes,
            pulse_batch_size=args.pulse_batch_size,
            num_workers=args.num_workers,
        )
        if not args.skip_condition_eval
        else {}
    )

    report = {
        "experiment": experiment.name,
        "best_epoch": int(checkpoint.get("epoch", -1)),
        "best_val_accuracy": float(checkpoint.get("val_accuracy", -1.0)),
        "gaf_method": args.gaf_method,
        "device": str(device),
        "test": test_metrics,
        "conditions": condition_metrics,
    }
    report_path = Path(args.output_dir) / f"{experiment.name}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(checkpoint_path), "test": test_metrics}, indent=2))
    print(f"wrote {report_path}")


def train(args: argparse.Namespace) -> None:
    experiment, device, model, train_loader, val_loader, test_loader = build_loaders_and_model(args)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.1,
        patience=args.lr_patience,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{experiment.name}_best.pt"
    report_path = output_dir / f"{experiment.name}_report.json"

    for epoch in range(1, args.epochs + 1):
        try:
            train_metrics = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                num_classes=experiment.num_classes,
                pulse_batch_size=args.pulse_batch_size,
                scaler=scaler,
            )
            val_metrics = run_epoch(
                model,
                val_loader,
                None,
                device,
                num_classes=experiment.num_classes,
                pulse_batch_size=args.pulse_batch_size,
            )
        except torch.OutOfMemoryError:
            if device.type == "cuda" and args.device == "auto":
                print("cuda oom detected, retrying on cpu")
                torch.cuda.empty_cache()
                device = torch.device("cpu")
                model = model.to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="max",
                    factor=0.1,
                    patience=args.lr_patience,
                )
                scaler = torch.amp.GradScaler("cuda", enabled=False)
                train_metrics = run_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    num_classes=experiment.num_classes,
                    pulse_batch_size=args.pulse_batch_size,
                    scaler=scaler,
                )
                val_metrics = run_epoch(
                    model,
                    val_loader,
                    None,
                    device,
                    num_classes=experiment.num_classes,
                    pulse_batch_size=args.pulse_batch_size,
                )
            else:
                raise
        scheduler.step(val_metrics["accuracy"])
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch={epoch} "
            f"lr={current_lr:.6g} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_mr={val_metrics['mean_recall']:.4f} "
            f"val_mp={val_metrics['mean_precision']:.4f} "
            f"val_miou={val_metrics['mean_iou']:.4f}"
        )
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "experiment": experiment.name,
                    "epoch": epoch,
                    "val_accuracy": best_val_acc,
                    "gaf_method": args.gaf_method,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improve += 1

        if epoch >= args.min_epochs and epochs_without_improve >= args.early_stop_patience:
            print(f"early stop at epoch={epoch} best_epoch={best_epoch} best_val_acc={best_val_acc:.4f}")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = run_epoch(
        model,
        test_loader,
        None,
        device,
        num_classes=experiment.num_classes,
        pulse_batch_size=args.pulse_batch_size,
    )
    condition_metrics = (
        evaluate_conditions(
            model=model,
            dataset_root=Path(args.dataset_root),
            experiment_name=experiment.name,
            batch_size=args.batch_size,
            gaf_method=args.gaf_method,
            device=device,
            num_classes=experiment.num_classes,
            pulse_batch_size=args.pulse_batch_size,
            num_workers=args.num_workers,
        )
        if not args.skip_condition_eval
        else {}
    )

    report = {
        "experiment": experiment.name,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "gaf_method": args.gaf_method,
        "device": str(device),
        "test": test_metrics,
        "conditions": condition_metrics,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best_val_accuracy": best_val_acc, "test": test_metrics}, indent=2))
    print(f"wrote {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the reconstructed MSAD model")
    parser.add_argument("--experiment", default="experiment_1", choices=DEFAULT_EXPERIMENTS.keys())
    parser.add_argument("--dataset-root", default="artifacts/datasets")
    parser.add_argument("--output-dir", default="artifacts/checkpoints")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--gaf-method", default="gasf", choices=["gasf", "gadf", "both"])
    parser.add_argument("--pulse-batch-size", type=int, default=256)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--lr-patience", type=int, default=6)
    parser.add_argument("--early-stop-patience", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-mixed-in-memory", action="store_true")
    parser.add_argument("--skip-condition-eval", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--limit-train-sequences", type=int, default=0)
    parser.add_argument("--limit-val-sequences", type=int, default=0)
    parser.add_argument("--limit-test-sequences", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    if parsed_args.eval_only:
        run_evaluation_only(parsed_args)
    else:
        train(parsed_args)
