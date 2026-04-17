from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiment_configs import (
    DEFAULT_CONDITION_SAMPLES,
    DEFAULT_EXPERIMENTS,
    DEFAULT_MIXED_SAMPLES,
    DEFAULT_SEQUENCE_LENGTH,
    ExperimentSpec,
    NOISE_LABEL,
    RadarMode,
    TargetSpec,
)


FEATURE_NAMES = ("TOA", "RF", "PW", "PA", "DOA")


@dataclass
class SequenceBatch:
    features: np.ndarray
    labels: np.ndarray
    loss_rates: np.ndarray
    noise_ratios: np.ndarray


class DatasetWriter:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def write_npz(self, relative_path: str, **arrays: np.ndarray) -> Path:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return path

    def write_json(self, relative_path: str, payload: dict) -> Path:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def _sample_range(bounds: tuple[float, float], rng: np.random.Generator, count: int) -> np.ndarray:
    low, high = bounds
    if low == high:
        return np.full(count, low, dtype=np.float32)
    return rng.uniform(low, high, size=count).astype(np.float32)


def _patterned_values(
    bounds: tuple[float, float],
    pattern: str,
    count: int,
    rng: np.random.Generator,
    dwell_repeats: int = 8,
) -> np.ndarray:
    low, high = bounds
    if pattern == "fixed":
        value = low if low == high else float(rng.uniform(low, high))
        return np.full(count, value, dtype=np.float32)

    if pattern == "agile":
        return _sample_range(bounds, rng, count)

    if pattern == "stagger":
        values = _sample_range(bounds, rng, 3)
        return np.resize(values, count).astype(np.float32)

    if pattern == "d&s":
        dwell_values = _sample_range(bounds, rng, 3)
        expanded = []
        for value in dwell_values:
            expanded.extend([value] * dwell_repeats)
        return np.resize(np.asarray(expanded, dtype=np.float32), count)

    if pattern == "jittered":
        base = low if low == high else float(rng.uniform(low, high))
        jitter_span = max((high - low) * 0.5, base * 0.08, 1.0)
        values = base + rng.uniform(-jitter_span, jitter_span, size=count)
        return np.clip(values, low, high if high > low else base).astype(np.float32)

    raise ValueError(f"Unsupported parameter pattern {pattern!r}")


def _segment_lengths(total: int, parts: int, rng: np.random.Generator) -> list[int]:
    if parts == 1:
        return [total]
    cut_points = sorted(rng.choice(np.arange(1, total), size=parts - 1, replace=False).tolist())
    boundaries = [0, *cut_points, total]
    return [boundaries[idx + 1] - boundaries[idx] for idx in range(parts)]


def _generate_target_pulses(
    target: TargetSpec,
    target_count: int,
    loss_rate: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    mode_lengths = _segment_lengths(target_count, len(target.modes), rng)
    toa_segments = []
    feature_segments = []
    time_cursor = 0.0

    for mode, count in zip(target.modes, mode_lengths):
        pw_values = _patterned_values(mode.pw_range_us, mode.pw_pattern, count, rng, mode.dwell_repeats)
        rf_values = _patterned_values(mode.rf_range_mhz, mode.rf_pattern, count, rng, mode.dwell_repeats)
        pri_values = _patterned_values(mode.pri_range_us, mode.pri_pattern, count, rng, mode.dwell_repeats)
        pa_values = _sample_range(mode.pa_range_dbm, rng, count)
        doa_values = _sample_range(mode.doa_range_deg, rng, count)

        toa = time_cursor + np.cumsum(pri_values)
        time_cursor = float(toa[-1] + pri_values[-1])
        toa_segments.append(toa.astype(np.float32))
        feature_segments.append(
            np.stack([rf_values, pw_values, pa_values, doa_values], axis=1).astype(np.float32)
        )

    toa = np.concatenate(toa_segments, axis=0)
    feature_block = np.concatenate(feature_segments, axis=0)
    keep_mask = rng.random(feature_block.shape[0]) >= loss_rate
    labels = np.full(int(np.sum(keep_mask)), target.label, dtype=np.int64)
    return np.column_stack([toa[keep_mask], feature_block[keep_mask]]), labels


def _generate_noise_pulses(count: int, horizon: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if count <= 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64)

    toa = np.sort(rng.uniform(0.0, max(horizon, 1.0), size=count)).astype(np.float32)
    rf = rng.uniform(7800.0, 9900.0, size=count).astype(np.float32)
    pw = rng.uniform(80.0, 220.0, size=count).astype(np.float32)
    pa = rng.uniform(-48.0, -25.0, size=count).astype(np.float32)
    doa = rng.uniform(30.0, 45.0, size=count).astype(np.float32)
    features = np.column_stack([toa, rf, pw, pa, doa]).astype(np.float32)
    labels = np.full(count, NOISE_LABEL, dtype=np.int64)
    return features, labels


def generate_sequence(
    experiment: ExperimentSpec,
    loss_rate: float,
    noise_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    target_count = len(experiment.targets)
    mean_target_pulses = experiment.sequence_length / max(
        target_count * (1.0 - loss_rate) + noise_ratio,
        1e-6,
    )
    per_target = max(int(round(mean_target_pulses)), 12)

    target_blocks = []
    label_blocks = []
    for target in experiment.targets:
        pulses, labels = _generate_target_pulses(
            target=target,
            target_count=per_target,
            loss_rate=loss_rate,
            rng=rng,
        )
        target_blocks.append(pulses)
        label_blocks.append(labels)

    target_features = np.concatenate(target_blocks, axis=0)
    target_labels = np.concatenate(label_blocks, axis=0)
    noise_count = int(round(noise_ratio * per_target))

    noise_features, noise_labels = _generate_noise_pulses(
        count=noise_count,
        horizon=float(np.max(target_features[:, 0])) if len(target_features) else 1.0,
        rng=rng,
    )

    all_features = np.concatenate([target_features, noise_features], axis=0)
    all_labels = np.concatenate([target_labels, noise_labels], axis=0)
    order = np.argsort(all_features[:, 0], kind="stable")
    sorted_features = all_features[order]
    sorted_labels = all_labels[order]

    if sorted_features.shape[0] < experiment.sequence_length:
        extra_count = experiment.sequence_length - sorted_features.shape[0]
        extra_noise, extra_labels = _generate_noise_pulses(
            count=extra_count,
            horizon=float(np.max(sorted_features[:, 0])) if len(sorted_features) else 1.0,
            rng=rng,
        )
        sorted_features = np.concatenate([sorted_features, extra_noise], axis=0)
        sorted_labels = np.concatenate([sorted_labels, extra_labels], axis=0)
        order = np.argsort(sorted_features[:, 0], kind="stable")
        sorted_features = sorted_features[order]
        sorted_labels = sorted_labels[order]

    sorted_features = sorted_features[: experiment.sequence_length]
    sorted_labels = sorted_labels[: experiment.sequence_length]
    return sorted_features.astype(np.float32), sorted_labels.astype(np.int64)


def generate_batch(
    experiment: ExperimentSpec,
    sample_count: int,
    loss_sampler,
    noise_sampler,
    seed: int,
) -> SequenceBatch:
    rng = np.random.default_rng(seed)
    features = np.zeros((sample_count, experiment.sequence_length, 5), dtype=np.float32)
    labels = np.full((sample_count, experiment.sequence_length), NOISE_LABEL, dtype=np.int64)
    loss_rates = np.zeros(sample_count, dtype=np.float32)
    noise_ratios = np.zeros(sample_count, dtype=np.float32)

    for index in range(sample_count):
        loss_rate = float(loss_sampler(rng))
        noise_ratio = float(noise_sampler(rng))
        sequence, sequence_labels = generate_sequence(
            experiment=experiment,
            loss_rate=loss_rate,
            noise_ratio=noise_ratio,
            rng=rng,
        )
        features[index] = sequence
        labels[index] = sequence_labels
        loss_rates[index] = loss_rate
        noise_ratios[index] = noise_ratio

    return SequenceBatch(
        features=features,
        labels=labels,
        loss_rates=loss_rates,
        noise_ratios=noise_ratios,
    )


def _random_sampler(low: float, high: float):
    return lambda rng: rng.uniform(low, high)


def _constant_sampler(value: float):
    return lambda rng: value


def _split_indices(sample_count: int) -> dict[str, np.ndarray]:
    indices = np.arange(sample_count)
    train_end = int(sample_count * 0.8)
    val_end = int(sample_count * 0.9)
    return {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }


def _condition_grid() -> list[tuple[str, float, float]]:
    conditions = [("clean", 0.0, 0.0)]
    for value in (0.1, 0.2, 0.3, 0.4, 0.5):
        conditions.append((f"loss_{value:.1f}", value, 0.0))
        conditions.append((f"noise_{value:.1f}", 0.0, value))
        conditions.append((f"loss_noise_{value:.1f}", value, value))
    return conditions


def _bundle_manifest(experiment: ExperimentSpec) -> dict:
    return {
        "experiment": experiment.to_dict(),
        "feature_names": FEATURE_NAMES,
        "label_meaning": {
            "0": "random noise pulse",
            "1..N": "target labels exactly as listed in the paper tables",
        },
        "dataset_rules": {
            "mixed_samples": experiment.mixed_samples,
            "condition_samples": experiment.condition_samples,
            "sequence_length": experiment.sequence_length,
            "mixed_training_ranges": {"rho_l": [0.0, 0.5], "rho_n": [0.0, 0.5]},
            "condition_grid": _condition_grid(),
            "raw_input_features": FEATURE_NAMES,
            "dtoa_rule": "first-order TOA difference with first pulse DTOA fixed to zero",
        },
    }


def generate_experiment_datasets(
    experiment: ExperimentSpec,
    writer: DatasetWriter,
    seed: int = 20260416,
) -> None:
    mixed = generate_batch(
        experiment=experiment,
        sample_count=experiment.mixed_samples,
        loss_sampler=_random_sampler(0.0, 0.5),
        noise_sampler=_random_sampler(0.0, 0.5),
        seed=seed,
    )
    writer.write_npz(
        f"{experiment.name}/mixed_dataset.npz",
        features=mixed.features,
        labels=mixed.labels,
        loss_rates=mixed.loss_rates,
        noise_ratios=mixed.noise_ratios,
    )
    writer.write_json(
        f"{experiment.name}/mixed_splits.json",
        {split: indices.tolist() for split, indices in _split_indices(experiment.mixed_samples).items()},
    )

    for offset, (condition_name, loss_value, noise_value) in enumerate(_condition_grid(), start=1):
        condition_batch = generate_batch(
            experiment=experiment,
            sample_count=experiment.condition_samples,
            loss_sampler=_constant_sampler(loss_value),
            noise_sampler=_constant_sampler(noise_value),
            seed=seed + offset,
        )
        writer.write_npz(
            f"{experiment.name}/conditions/{condition_name}.npz",
            features=condition_batch.features,
            labels=condition_batch.labels,
            loss_rates=condition_batch.loss_rates,
            noise_ratios=condition_batch.noise_ratios,
        )

    writer.write_json(f"{experiment.name}/manifest.json", _bundle_manifest(experiment))


if __name__ == "__main__":
    writer = DatasetWriter(Path("artifacts/datasets"))
    generate_experiment_datasets(DEFAULT_EXPERIMENTS["experiment_1"], writer, seed=1234)
    print("dataset bundle generated for experiment_1")
