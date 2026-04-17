from __future__ import annotations

from typing import Iterable

import numpy as np


BASE_FEATURES = ("DTOA", "RF", "PW", "PA", "DOA")
TRANSFORM_NAMES = (
    "identity",
    "square",
    "sqrt_abs",
    "cube",
    "cuberoot_abs",
    "abs_plus_1",
    "log2_abs_plus_1",
    "exp_sin",
    "ln_abs_plus_1",
    "exp_abs_sin",
    "log10_abs_plus_1",
    "pow10_abs_sin",
    "sin_deg",
    "tan_deg",
    "inv_abs_plus_1",
)


def expanded_feature_names(base_features: Iterable[str] = BASE_FEATURES) -> list[str]:
    names: list[str] = []
    for transform_name in TRANSFORM_NAMES:
        for feature_name in base_features:
            names.append(f"{feature_name}_{transform_name}")
    return names


def expand_pdw(pdw_data: np.ndarray, compute_dtoa: bool = True) -> np.ndarray:
    """Mirror the verified DDE preprocessing: DTOA + 15 transforms + min-max normalization."""

    feats = np.asarray(pdw_data, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] != 5:
        raise ValueError(f"Expected shape (N, 5), got {feats.shape!r}")

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    feats = np.clip(feats, a_min=-10000.0, a_max=10000.0)
    pulse_count = feats.shape[0]

    if compute_dtoa and pulse_count > 0:
        feats = feats.copy()
        raw_toa = feats[:, 0]
        dtoa = np.empty_like(raw_toa)
        dtoa[0] = 0.0
        if pulse_count > 1:
            dtoa[1:] = np.diff(raw_toa)
            dtoa[1:] = np.maximum(dtoa[1:], 0.0)
        feats[:, 0] = dtoa

    abs_v = np.abs(feats)
    v_plus_1 = abs_v + 1.0
    transforms = [
        feats,
        np.square(feats),
        np.sqrt(abs_v),
        np.power(feats, 3),
        np.power(abs_v, 1.0 / 3.0),
        v_plus_1,
        np.log2(v_plus_1),
        np.exp(np.sin(feats)),
        np.log(v_plus_1),
        np.exp(np.abs(np.sin(feats))),
        np.log10(v_plus_1),
        np.power(10.0, np.abs(np.sin(feats))),
        np.sin(feats * np.pi / 180.0),
        np.tan(feats * np.pi / 180.0),
        1.0 / v_plus_1,
    ]

    expanded = np.hstack(transforms)
    expanded = np.nan_to_num(expanded, nan=0.0, posinf=1e6, neginf=-1e6)

    col_min = np.min(expanded, axis=0)
    col_max = np.max(expanded, axis=0)
    col_range = np.where((col_max - col_min) < 1e-12, 1.0, col_max - col_min)
    norm_01 = (expanded - col_min) / col_range
    norm = norm_01 * 2.0 - 1.0
    return np.clip(norm, a_min=-1.0, a_max=1.0).astype(np.float32)


if __name__ == "__main__":
    sample = np.array(
        [
            [100.0, 9300.2, 15.0, 0.8, 120.5],
            [250.0, 9300.5, 14.8, 0.7, 120.6],
            [410.0, 9301.1, 15.2, 0.9, 121.0],
        ],
        dtype=np.float32,
    )
    expanded = expand_pdw(sample)
    print("input:", sample.shape)
    print("expanded:", expanded.shape)
    print("range:", float(expanded.min()), float(expanded.max()))
