from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_TRACKED_TROUGH = re.compile(r"^tracked_dip_(?P<center>-?\d+(?:\.\d+)?)_wavelength_nm$")


def _safe_stat(values: np.ndarray, fn, default: float = 0.0) -> float:
    return default if values.size == 0 else float(fn(values))


def _top_k_dips(y: np.ndarray, k: int, min_separation: int) -> list[int]:
    order = np.argsort(y)
    selected: list[int] = []
    for idx in order:
        idx_int = int(idx)
        if all(abs(idx_int - prev) >= min_separation for prev in selected):
            selected.append(idx_int)
        if len(selected) >= k:
            break
    return sorted(selected)


def extract_physics_features(
    x: np.ndarray,
    wavelength_nm: np.ndarray,
    *,
    num_dips: int = 6,
    num_bands: int = 8,
    tracked_centers_nm: list[float] | tuple[float, ...] | None = None,
    tracked_half_window_nm: float = 35.0,
) -> tuple[np.ndarray, list[str]]:
    if x.ndim != 2:
        raise ValueError("x must have shape [n_samples, n_points]")
    if x.shape[1] != len(wavelength_nm):
        raise ValueError("wavelength length must match x.shape[1]")

    names: list[str] = [
        "global_mean",
        "global_std",
        "global_min",
        "global_max",
        "global_range",
        "argmin_wavelength_nm",
        "argmax_wavelength_nm",
        "area_trapz",
        "first_derivative_mean",
        "first_derivative_std",
        "second_derivative_std",
    ]
    tracked_centers = [float(v) for v in (tracked_centers_nm or [1599.0])]
    tracked_half_window = float(tracked_half_window_nm)
    for center in tracked_centers:
        label = int(round(center))
        names.extend(
            [
                f"tracked_dip_{label}_wavelength_nm",
                f"tracked_dip_{label}_intensity",
                f"tracked_dip_{label}_local_slope",
            ]
        )
    for i in range(num_dips):
        names.extend([f"dip_{i + 1}_wavelength_nm", f"dip_{i + 1}_intensity", f"dip_{i + 1}_local_slope"])
    for i in range(num_bands):
        names.extend([f"band_{i + 1}_mean", f"band_{i + 1}_std", f"band_{i + 1}_min"])

    rows: list[list[float]] = []
    band_edges = np.linspace(wavelength_nm[0], wavelength_nm[-1], num_bands + 1)
    min_separation = max(1, len(wavelength_nm) // max(20, num_dips * 10))

    for y in x:
        dy = np.gradient(y, wavelength_nm)
        ddy = np.gradient(dy, wavelength_nm)
        argmin = int(np.argmin(y))
        argmax = int(np.argmax(y))
        row: list[float] = [
            float(np.mean(y)),
            float(np.std(y)),
            float(np.min(y)),
            float(np.max(y)),
            float(np.max(y) - np.min(y)),
            float(wavelength_nm[argmin]),
            float(wavelength_nm[argmax]),
            float(np.trapezoid(y, wavelength_nm)),
            float(np.mean(dy)),
            float(np.std(dy)),
            float(np.std(ddy)),
        ]

        for center in tracked_centers:
            mask = (wavelength_nm >= center - tracked_half_window) & (
                wavelength_nm <= center + tracked_half_window
            )
            if np.any(mask):
                indices = np.flatnonzero(mask)
                local_idx = indices[int(np.argmin(y[mask]))]
                row.extend([float(wavelength_nm[local_idx]), float(y[local_idx]), float(dy[local_idx])])
            else:
                row.extend([0.0, 0.0, 0.0])

        dips = _top_k_dips(y, num_dips, min_separation=min_separation)
        for idx in dips:
            row.extend([float(wavelength_nm[idx]), float(y[idx]), float(dy[idx])])
        for _ in range(num_dips - len(dips)):
            row.extend([0.0, 0.0, 0.0])

        for band_idx in range(num_bands):
            lo, hi = band_edges[band_idx], band_edges[band_idx + 1]
            mask = (
                (wavelength_nm >= lo) & (wavelength_nm <= hi)
                if band_idx == num_bands - 1
                else (wavelength_nm >= lo) & (wavelength_nm < hi)
            )
            values = y[mask]
            row.extend(
                [
                    _safe_stat(values, np.mean),
                    _safe_stat(values, np.std),
                    _safe_stat(values, np.min),
                ]
            )
        rows.append(row)

    return np.asarray(rows, dtype=np.float32), names


def fit_feature_standardizer(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True).astype(np.float32)
    std = train.std(axis=0, keepdims=True).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def apply_feature_standardizer(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((arr - mean) / std).astype(np.float32)


def design_matrix(temperature_salinity: np.ndarray) -> np.ndarray:
    values = np.asarray(temperature_salinity, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("expected [n, 2] temperature/salinity values")
    t, sal = values[:, 0], values[:, 1]
    return np.column_stack([np.ones(len(values)), t, t**2, sal, t * sal])


def tracked_trough_metadata(feature_names: list[str]) -> tuple[list[int], np.ndarray]:
    indices: list[int] = []
    centers: list[float] = []
    for index, name in enumerate(feature_names):
        match = _TRACKED_TROUGH.match(name)
        if match:
            indices.append(index)
            centers.append(float(match.group("center")))
    if not indices:
        raise ValueError("no tracked trough wavelength feature is available")
    return indices, np.asarray(centers, dtype=np.float64)


def fit_forward_trough_calibrator(
    labels: np.ndarray,
    physics: np.ndarray,
    feature_names: list[str],
    ridge_alpha: float = 1e-3,
) -> dict:
    indices, centers = tracked_trough_metadata(feature_names)
    x = design_matrix(labels)
    y = np.asarray(physics, dtype=np.float64)[:, indices]
    penalty = ridge_alpha * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    coefficients = [np.linalg.solve(x.T @ x + penalty, x.T @ y[:, col]) for col in range(y.shape[1])]
    return {
        "indices": indices,
        "centers_nm": centers.astype(np.float32),
        "coefficients": np.asarray(coefficients, dtype=np.float32),
    }


def predict_forward_troughs(labels: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return design_matrix(labels) @ np.asarray(coefficients, dtype=np.float64).T


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]
) -> dict[str, dict[str, float]]:
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    result: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(target_names):
        err = y_pred[:, idx] - y_true[:, idx]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        nonzero = np.abs(y_true[:, idx]) > 1e-8
        mape = (
            float(np.mean(np.abs(err[nonzero] / y_true[nonzero, idx])) * 100.0)
            if np.any(nonzero)
            else float("nan")
        )
        denom = float(np.sum((y_true[:, idx] - np.mean(y_true[:, idx])) ** 2))
        r2 = 1.0 - float(np.sum(err**2)) / denom if denom > 0 else float("nan")
        result[name] = {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}
    return result


@dataclass
class CMIPCQDReport:
    selected_idx: np.ndarray
    confidence: np.ndarray
    audit: dict[str, Any] = field(default_factory=dict)


def _pairwise_sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A64 = A.astype(np.float64, copy=False)
    B64 = B.astype(np.float64, copy=False)
    A2 = np.sum(A64 * A64, axis=1, keepdims=True)
    B2 = np.sum(B64 * B64, axis=1, keepdims=True).T
    return np.clip(A2 + B2 - 2.0 * A64 @ B64.T, 0.0, None)


def _knn_indices_and_dists(query: np.ndarray, ref: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    sqd = _pairwise_sq_dist(query, ref)
    k = min(k, ref.shape[0])
    idx = np.argpartition(sqd, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(query.shape[0])[:, None]
    dists_partial = sqd[rows, idx]
    order = np.argsort(dists_partial, axis=1)
    return idx[rows, order], np.sqrt(dists_partial[rows, order])


def _knn_inverse_labels(
    query_features: np.ndarray,
    ref_features: np.ndarray,
    ref_labels: np.ndarray,
    k: int,
    self_excluded: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    idx, dists = _knn_indices_and_dists(query_features, ref_features, k)
    if self_excluded:
        idx, dists = idx[:, 1:], dists[:, 1:]

    med_scale = np.median(dists, axis=1, keepdims=True)
    med_scale = np.where(med_scale < 1e-9, 1.0, med_scale)
    weights = np.exp(-dists / med_scale)
    weights_sum = weights.sum(axis=1, keepdims=True)
    weights = weights / np.where(weights_sum < 1e-12, 1.0, weights_sum)
    return np.einsum("nk,nkt->nt", weights, ref_labels[idx]), dists.mean(axis=1)


def calibrate_inverse_tau(
    real_features: np.ndarray,
    real_labels: np.ndarray,
    k: int = 7,
    quantile: float = 0.75,
) -> dict[str, float]:
    n = real_features.shape[0]
    if n <= k:
        raise ValueError(f"real training samples too few (n={n}) for k={k} LOO calibration")
    y_hat, _ = _knn_inverse_labels(real_features, real_features, real_labels, k=k + 1, self_excluded=True)
    e = np.abs(y_hat - real_labels)
    tau_T = float(np.quantile(e[:, 0], quantile))
    tau_S = float(np.quantile(e[:, 1], quantile))
    return {
        "tau_T": max(tau_T, 1e-6),
        "tau_S": max(tau_S, 1e-6),
        "loo_temp_p50": float(np.median(e[:, 0])),
        "loo_sal_p50": float(np.median(e[:, 1])),
    }


def _compute_condition_bin_ids(y: np.ndarray, y_train: np.ndarray, bins: tuple[int, int]) -> np.ndarray:
    lo = y_train.min(axis=0)
    hi = y_train.max(axis=0)
    scaled = np.clip((y - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0 - 1e-9)
    ti = np.floor(scaled[:, 0] * bins[0]).astype(np.int32)
    si = np.floor(scaled[:, 1] * bins[1]).astype(np.int32)
    return ti * bins[1] + si


def _train_bin_ratios(y_train: np.ndarray, bins: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    ids = _compute_condition_bin_ids(y_train, y_train, bins)
    counts = np.bincount(ids, minlength=bins[0] * bins[1]).astype(np.float64)
    return counts / max(counts.sum(), 1.0), counts


def _mmr_select_within_bin(
    z_syn_bin: np.ndarray,
    Q_bin: np.ndarray,
    quota: int,
    diversity_weight: float,
) -> np.ndarray:
    n = z_syn_bin.shape[0]
    quota = min(quota, n)
    if quota <= 0:
        return np.empty(0, dtype=np.int64)
    selected = [int(np.argmax(Q_bin))]
    remaining = set(range(n)) - {selected[0]}
    Q_max = max(float(Q_bin.max()), 1e-12)
    while len(selected) < quota and remaining:
        rem = np.asarray(sorted(remaining))
        min_d = np.sqrt(_pairwise_sq_dist(z_syn_bin[rem], z_syn_bin[selected]).min(axis=1))
        novelty_norm = min_d / max(float(min_d.max()), 1e-12)
        score = (1.0 - diversity_weight) * (Q_bin[rem] / Q_max) + diversity_weight * novelty_norm
        pick = int(rem[np.argmax(score)])
        selected.append(pick)
        remaining.discard(pick)
    return np.asarray(selected, dtype=np.int64)


def compute_manifold_distances(
    reference_pca: np.ndarray,
    synthetic_pca: np.ndarray,
    *,
    manifold_percentile: float = 95.0,
) -> tuple[float, np.ndarray]:
    ref = np.asarray(reference_pca, dtype=np.float64)
    syn = np.asarray(synthetic_pca, dtype=np.float64)
    scale = ref.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    ref_s = ref / scale
    syn_s = syn / scale
    ref_dist = ((ref_s[:, None, :] - ref_s[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(ref_dist, np.inf)
    radius = float(np.percentile(np.sqrt(ref_dist.min(axis=1)), manifold_percentile))
    nearest = np.sqrt(((syn_s[:, None, :] - ref_s[None, :, :]) ** 2).sum(axis=2).min(axis=1))
    return radius, nearest


def select_cmi_pcqd(
    *,
    F_real: np.ndarray,
    y_real: np.ndarray,
    z_real_norm: np.ndarray,
    F_syn: np.ndarray,
    y_syn: np.ndarray,
    z_syn_norm: np.ndarray,
    trough_mae_syn_nm: np.ndarray,
    nearest_manifold_dist_syn: np.ndarray,
    manifold_radius: float,
    max_conditional_trough_mae_nm: float = 8.0,
    hard_reject_trough_mae_nm: float = 16.0,
    target_count: int = 2000,
    min_accepted_samples: int = 1200,
    condition_bins: tuple[int, int] = (4, 6),
    diversity_weight: float = 0.45,
    min_per_nonempty_bin: int = 100,
    knn_k: int = 7,
    tau_quantile: float = 0.75,
    w_phys: float = 0.15,
    w_manifold: float = 0.10,
    w_temp: float = 0.20,
    w_sal: float = 0.55,
    confidence_clip: tuple[float, float] = (0.25, 2.0),
) -> CMIPCQDReport:
    n_syn = F_syn.shape[0]
    if n_syn == 0:
        raise RuntimeError("no synthetic candidates provided to PCST selector")

    safe_mask = (nearest_manifold_dist_syn <= manifold_radius) & (
        trough_mae_syn_nm <= hard_reject_trough_mae_nm
    )
    safe_count = int(safe_mask.sum())
    if safe_count < min_accepted_samples:
        raise RuntimeError(
            f"PCST: safe candidates {safe_count} < min_accepted_samples {min_accepted_samples}"
        )

    safe_idx = np.flatnonzero(safe_mask)
    F_safe = F_syn[safe_idx]
    y_safe = y_syn[safe_idx]
    y_hat, _ = _knn_inverse_labels(F_safe, F_real, y_real, k=knn_k)
    e_T = np.abs(y_hat[:, 0] - y_safe[:, 0])
    e_S = np.abs(y_hat[:, 1] - y_safe[:, 1])

    tau = calibrate_inverse_tau(F_real, y_real, k=knn_k, quantile=tau_quantile)
    q_T = np.exp(-e_T / tau["tau_T"])
    q_S = np.exp(-e_S / tau["tau_S"])
    q_phys = np.exp(-trough_mae_syn_nm[safe_idx] / max(max_conditional_trough_mae_nm, 1e-6))
    q_manifold = np.exp(-nearest_manifold_dist_syn[safe_idx] / max(manifold_radius, 1e-6))
    Q = w_phys * q_phys + w_manifold * q_manifold + w_temp * q_T + w_sal * q_S

    train_ratios, train_counts = _train_bin_ratios(y_real, condition_bins)
    n_bins = condition_bins[0] * condition_bins[1]
    bin_ids_safe = _compute_condition_bin_ids(y_safe, y_real, condition_bins)

    quotas = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        if train_counts[b] > 0:
            quotas[b] = max(int(round(train_ratios[b] * target_count)), min_per_nonempty_bin)

    total = int(quotas.sum())
    if total > target_count:
        for _ in range(50):
            excess = int(quotas.sum()) - target_count
            if excess <= 0:
                break
            over = np.where(quotas > min_per_nonempty_bin)[0]
            if over.size == 0:
                break
            step = min(excess, over.size)
            order = np.argsort(-quotas[over])
            for i in range(step):
                quotas[over[order[i]]] -= 1
    elif total < target_count:
        while int(quotas.sum()) < target_count:
            deficit = target_count - int(quotas.sum())
            non_empty = np.where(train_counts > 0)[0]
            if non_empty.size == 0:
                break
            take = min(deficit, non_empty.size)
            order = np.argsort(-train_ratios[non_empty])
            for i in range(take):
                quotas[non_empty[order[i]]] += 1

    selected_in_safe: list[int] = []
    z_syn_safe = z_syn_norm[safe_idx]
    for b in range(n_bins):
        if quotas[b] == 0:
            continue
        cand = np.flatnonzero(bin_ids_safe == b)
        if cand.size == 0:
            continue
        quota = int(min(quotas[b], cand.size))
        picks_local = (
            np.arange(cand.size)
            if quota == cand.size
            else _mmr_select_within_bin(z_syn_safe[cand], Q[cand], quota, diversity_weight)
        )
        selected_in_safe.extend(cand[picks_local].tolist())

    selected_in_safe_arr = np.asarray(sorted(set(selected_in_safe)), dtype=np.int64)
    if selected_in_safe_arr.size < target_count:
        remaining_pool = np.setdiff1d(
            np.arange(safe_idx.size), selected_in_safe_arr, assume_unique=False
        )
        if remaining_pool.size > 0:
            need = target_count - selected_in_safe_arr.size
            fillers = remaining_pool[np.argsort(-Q[remaining_pool])[:need]]
            selected_in_safe_arr = np.sort(np.concatenate([selected_in_safe_arr, fillers]))

    selected_count = int(selected_in_safe_arr.size)
    if selected_count < min_accepted_samples:
        raise RuntimeError(f"PCST: selected {selected_count} < min_accepted_samples {min_accepted_samples}")

    Q_selected = Q[selected_in_safe_arr]
    confidence = np.clip(
        Q_selected / max(float(Q_selected.mean()), 1e-9), confidence_clip[0], confidence_clip[1]
    ).astype(np.float32)
    c_mean = float(confidence.mean())
    if c_mean > 1e-9:
        confidence = confidence / c_mean

    ess = float((confidence.sum() ** 2) / (np.sum(confidence**2) + 1e-12))
    audit = {
        "candidate_count": int(n_syn),
        "safe_candidate_count": int(safe_count),
        "selected_count": selected_count,
        "effective_sample_size": ess,
        "manifold_radius": float(manifold_radius),
        "tau_T": tau["tau_T"],
        "tau_S": tau["tau_S"],
    }
    return CMIPCQDReport(
        selected_idx=safe_idx[selected_in_safe_arr].astype(np.int64),
        confidence=confidence,
        audit=audit,
    )
