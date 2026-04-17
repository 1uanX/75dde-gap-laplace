from __future__ import annotations

import numpy as np


EPS = 1e-8


def minmax_to_unit_interval(values: np.ndarray) -> np.ndarray:
    minimum = np.min(values, axis=-1, keepdims=True)
    maximum = np.max(values, axis=-1, keepdims=True)
    span = np.maximum(maximum - minimum, EPS)
    scaled = 2.0 * (values - minimum) / span - 1.0
    return np.clip(scaled, -1.0, 1.0)


def gasf(vector: np.ndarray) -> np.ndarray:
    unit = minmax_to_unit_interval(vector[np.newaxis, :])[0]
    radial = np.sqrt(np.clip(1.0 - unit**2, 0.0, 1.0))
    return np.outer(unit, unit) - np.outer(radial, radial)


def gadf(vector: np.ndarray) -> np.ndarray:
    unit = minmax_to_unit_interval(vector[np.newaxis, :])[0]
    radial = np.sqrt(np.clip(1.0 - unit**2, 0.0, 1.0))
    return np.outer(radial, unit) - np.outer(unit, radial)


class GAFConverter:
    def __init__(self, method: str = "gasf") -> None:
        supported = {"gasf", "gadf", "both"}
        if method not in supported:
            raise ValueError(f"Unsupported method {method!r}; choose from {supported}")
        self.method = method

    @property
    def out_channels(self) -> int:
        return 2 if self.method == "both" else 1

    def transform(self, data: np.ndarray) -> np.ndarray:
        vectors = np.asarray(data, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError(f"Expected shape (N, D), got {vectors.shape!r}")

        if self.method == "gasf":
            return np.stack([gasf(row) for row in vectors], axis=0)[:, np.newaxis, :, :]
        if self.method == "gadf":
            return np.stack([gadf(row) for row in vectors], axis=0)[:, np.newaxis, :, :]

        gasf_images = np.stack([gasf(row) for row in vectors], axis=0)
        gadf_images = np.stack([gadf(row) for row in vectors], axis=0)
        return np.stack([gasf_images, gadf_images], axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    sample = rng.normal(size=(4, 75)).astype(np.float32)
    images = GAFConverter(method="gasf").transform(sample)
    print("semantic:", sample.shape)
    print("pdg:", images.shape)
