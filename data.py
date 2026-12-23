from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MATRIX = PROJECT_ROOT / "data" / "spectra.npz"
DEFAULT_LABELS = PROJECT_ROOT / "data" / "labels.csv"


def resolve_project_path(path: str | Path | None, default: Path) -> Path:
    if path is None or str(path).strip() == "":
        return default
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    data["_config_path"] = str(config_path.resolve())
    data["_config_dir"] = str(config_path.resolve().parent)
    return data


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    except Exception:
        pass


def random_split(
    n_samples: int,
    *,
    seed: int,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be < 1")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    n_test = int(round(n_samples * test_fraction))
    n_val = int(round(n_samples * val_fraction))
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]
    return train_idx, val_idx, test_idx


class SpectralPCAReducer:
    mean_: np.ndarray
    components_: np.ndarray
    explained_variance_ratio_: np.ndarray
    singular_values_: np.ndarray
    n_components_selected_: int
    variance_threshold: float

    def __init__(
        self,
        n_components: int | None = None,
        variance_threshold: float = 0.99,
    ) -> None:
        self.n_components = n_components
        self.variance_threshold = variance_threshold

    def fit(self, X: np.ndarray) -> "SpectralPCAReducer":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got {X.ndim}-D")

        self.mean_ = X.mean(axis=0).astype(np.float32)
        X_c = X - self.mean_
        _, S, Vt = np.linalg.svd(X_c, full_matrices=False)
        evr = (S**2) / (np.sum(S**2) + 1e-12)

        if self.n_components is not None:
            k = min(int(self.n_components), len(S))
        else:
            k = min(int(np.searchsorted(np.cumsum(evr), self.variance_threshold) + 1), len(S))

        self.components_ = Vt[:k].astype(np.float32)
        self.explained_variance_ratio_ = evr.astype(np.float32)
        self.singular_values_ = S.astype(np.float32)
        self.n_components_selected_ = k
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return ((np.asarray(X, dtype=np.float32) - self.mean_) @ self.components_.T).astype(np.float32)

    def explained_variance_at_k(self, k: int) -> float:
        self._check_fitted()
        return float(np.sum(self.explained_variance_ratio_[:k]))

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        np.savez(
            str(path),
            mean=self.mean_,
            components=self.components_,
            explained_variance_ratio=self.explained_variance_ratio_,
            singular_values=self.singular_values_,
            n_components_selected=np.array([self.n_components_selected_], dtype=np.int32),
            variance_threshold=np.array([self.variance_threshold], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SpectralPCAReducer":
        data = np.load(str(path))
        obj = cls()
        obj.mean_ = data["mean"]
        obj.components_ = data["components"]
        obj.explained_variance_ratio_ = data["explained_variance_ratio"]
        obj.singular_values_ = data["singular_values"]
        obj.n_components_selected_ = int(data["n_components_selected"][0])
        obj.variance_threshold = float(data["variance_threshold"][0])
        return obj

    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("SpectralPCAReducer has not been fitted yet. Call .fit() first.")


@dataclass
class SpectrumBundle:
    x: np.ndarray
    x_raw_dbm: np.ndarray
    wavelength_nm: np.ndarray
    y: np.ndarray
    sample_id: np.ndarray
    labels: pd.DataFrame
    target_names: list[str]


def load_spectrum_bundle(config: dict[str, Any]) -> SpectrumBundle:
    data_cfg = config.get("data", {})
    npz_path = resolve_project_path(data_cfg.get("npz_path"), DEFAULT_MATRIX)
    labels_path = resolve_project_path(data_cfg.get("labels_path"), DEFAULT_LABELS)
    target_names = list(data_cfg.get("target_names", ["temperature_c", "salinity_ppt"]))

    if not npz_path.exists():
        raise FileNotFoundError(f"Matrix file not found: {npz_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label file not found: {labels_path}")

    payload = np.load(npz_path, allow_pickle=False)
    x_raw = payload["X_raw_dbm"].astype(np.float32)
    sample_id = payload["sample_id"].astype(str)
    wavelength_nm = payload["wavelength_nm"].astype(np.float64)

    labels = pd.read_csv(labels_path)
    if "sample_id" in labels.columns:
        label_ids = labels["sample_id"].astype(str).to_numpy()
        if len(label_ids) == len(sample_id) and not np.all(label_ids == sample_id):
            raise ValueError("sample_id order mismatch between matrix and labels")

    missing_targets = [name for name in target_names if name not in labels.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns in labels: {missing_targets}")

    exclude_types = data_cfg.get("exclude_experiment_types", [])
    if exclude_types and "experiment_type" in labels.columns:
        exclude = {str(value) for value in exclude_types}
        keep = ~labels["experiment_type"].astype(str).isin(exclude).to_numpy()
        if not np.all(keep):
            x_raw = x_raw[keep]
            sample_id = sample_id[keep]
            labels = labels.loc[keep].reset_index(drop=True)

    y = labels[target_names].to_numpy(dtype=np.float32)
    return SpectrumBundle(
        x=x_raw,
        x_raw_dbm=x_raw,
        wavelength_nm=wavelength_nm,
        y=y,
        sample_id=sample_id,
        labels=labels,
        target_names=target_names,
    )


class TorchSpectrumDataset:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        import torch

        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int):
        return {"x": self.x[index], "y": self.y[index]}
