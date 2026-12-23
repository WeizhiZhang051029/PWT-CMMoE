#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data import (
    SpectralPCAReducer,
    TorchSpectrumDataset,
    ensure_dir,
    load_config,
    load_spectrum_bundle,
    random_split,
    set_seed,
    write_json,
)
from models.gan import (
    AntiResonanceConfig,
    AntiResonancePINN,
    ConditionalVectorCritic,
    ConditionalVectorGenerator,
    antiresonance_trough_loss,
    calibrate_antiresonance_prior,
    gradient_penalty,
    smoothness_loss,
    soft_trough_locations,
)
from models.moe import (
    HeterogeneousMoE,
    apply_adapter_to_model,
    count_parameters,
    freeze_non_adapter,
)
from physics import (
    apply_feature_standardizer,
    compute_manifold_distances,
    design_matrix,
    extract_physics_features,
    fit_feature_standardizer,
    fit_forward_trough_calibrator,
    predict_forward_troughs,
    regression_metrics,
    select_cmi_pcqd,
)

ROOT = Path(__file__).resolve().parent
_SESSION_SEED: int | None = None


def _resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def _resolve_run_seed(config: dict) -> int:
    global _SESSION_SEED
    raw = config.get("seed")
    if raw is not None and str(raw).strip() != "":
        return int(raw)
    if _SESSION_SEED is None:
        _SESSION_SEED = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
    return _SESSION_SEED


class PCASpectralDataset(Dataset):
    def __init__(
        self,
        z: np.ndarray,
        physics: np.ndarray,
        y: np.ndarray,
        raw_spectrum: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        self.z = torch.as_tensor(z, dtype=torch.float32)
        self.physics = torch.as_tensor(physics, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.raw_spectrum = torch.as_tensor(raw_spectrum, dtype=torch.float32)
        self.sample_weight = (
            None if sample_weight is None else torch.as_tensor(sample_weight, dtype=torch.float32)
        )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "z": self.z[idx],
            "physics": self.physics[idx],
            "y": self.y[idx],
            "raw": self.raw_spectrum[idx],
        }
        if self.sample_weight is not None:
            item["sample_weight"] = self.sample_weight[idx]
        return item


def _standardize_arrays(train_arr: np.ndarray, *others: np.ndarray):
    mean = train_arr.mean(axis=0, keepdims=True)
    std = train_arr.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    normed = [((a - mean) / std).astype(np.float32) for a in (train_arr, *others)]
    return normed, mean.astype(np.float32), std.astype(np.float32)


def _load_balance_loss(route_weights: torch.Tensor) -> torch.Tensor:
    avg_usage = route_weights.mean(dim=0)
    return torch.sum(avg_usage * torch.softmax(avg_usage, dim=0)) * route_weights.shape[-1]


def _moment_matching_loss(fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    fake_flat = fake.flatten(1)
    real_flat = real.flatten(1)
    return ((fake_flat.mean(dim=1) - real_flat.mean(dim=1)) ** 2).mean() + (
        (fake_flat.std(dim=1) - real_flat.std(dim=1)) ** 2
    ).mean()


def _fit_empirical_soft_guide(
    spectra: np.ndarray,
    labels: np.ndarray,
    wavelengths_nm: np.ndarray,
    centers_nm: list[float],
    half_window_nm: float = 35.0,
) -> np.ndarray:
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=np.float64)
    troughs = []
    for center in centers_nm:
        mask = np.abs(wavelengths_nm - float(center)) <= half_window_nm
        if int(mask.sum()) < 3:
            raise ValueError("empirical trough window is empty")
        local = np.asarray(spectra)[:, mask]
        troughs.append(wavelengths_nm[mask][np.argmin(local, axis=1)])
    design = design_matrix(labels)
    return np.linalg.lstsq(design, np.stack(troughs, axis=1), rcond=None)[0].T.astype(np.float32)


def _empirical_soft_targets(
    temperature_salinity: torch.Tensor, coefficients: torch.Tensor
) -> torch.Tensor:
    t, sal = temperature_salinity[:, 0], temperature_salinity[:, 1]
    design = torch.stack([torch.ones_like(t), t, t.square(), sal, t * sal], dim=-1)
    return design @ coefficients.T


def _split_indices(n_samples: int, config: dict, seed: int):
    split_cfg = config.get("data", {}).get("split", {})
    return random_split(
        n_samples,
        seed=seed,
        val_fraction=float(split_cfg.get("val_fraction", 0.2)),
        test_fraction=float(split_cfg.get("test_fraction", 0.2)),
    )


def train_gan_stage(config_path: Path) -> None:
    config = load_config(config_path)
    seed = _resolve_run_seed(config)
    set_seed(seed)
    bundle = load_spectrum_bundle(config)
    gan_cfg = config.get("gan", {})
    output_dir = ensure_dir(_resolve_repo_path(gan_cfg.get("output_dir", "outputs/gan")))

    train_idx, _, _ = _split_indices(len(bundle.y), config, seed)

    condition = bundle.y[train_idx].astype(np.float32)
    condition_mean = condition.mean(axis=0, keepdims=True)
    condition_std = condition.std(axis=0, keepdims=True)
    condition_std[condition_std == 0] = 1.0
    condition = (condition - condition_mean) / condition_std

    train_spectra = bundle.x_raw_dbm[train_idx].astype(np.float32)
    pca_cfg = gan_cfg.get("pca", {}) or {}
    reducer = SpectralPCAReducer(
        n_components=pca_cfg.get("n_components"),
        variance_threshold=float(pca_cfg.get("variance_threshold", 0.99)),
    ).fit(train_spectra)
    z_train = reducer.transform(train_spectra)
    pca_components = reducer.components_.astype(np.float32)
    pca_mean = reducer.mean_.astype(np.float32)

    spectrum_mean = np.asarray(z_train.mean(axis=0, keepdims=True), dtype=np.float32)
    spectrum_std = np.asarray(z_train.std(axis=0, keepdims=True), dtype=np.float32)
    spectrum_std[spectrum_std < 1e-6] = 1.0
    z_norm = (z_train - spectrum_mean) / spectrum_std

    loader = DataLoader(
        TorchSpectrumDataset(z_norm, condition),
        batch_size=int(gan_cfg.get("batch_size", 16)),
        shuffle=True,
        drop_last=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spectrum_mean_t = torch.as_tensor(spectrum_mean, device=device, dtype=torch.float32)
    spectrum_std_t = torch.as_tensor(spectrum_std, device=device, dtype=torch.float32)
    pca_components_t = torch.as_tensor(pca_components, device=device)
    pca_mean_t = torch.as_tensor(pca_mean, device=device)
    cond_mean_t = torch.as_tensor(condition_mean, device=device, dtype=torch.float32)
    cond_std_t = torch.as_tensor(condition_std, device=device, dtype=torch.float32)

    latent_dim = int(gan_cfg.get("latent_dim", 64))
    generator = ConditionalVectorGenerator(latent_dim, condition_dim=2, output_dim=z_norm.shape[1]).to(device)
    critic = ConditionalVectorCritic(condition_dim=2, input_dim=z_norm.shape[1]).to(device)

    lr = float(gan_cfg.get("learning_rate", 1e-4))
    g_opt = torch.optim.AdamW(generator.parameters(), lr=lr, betas=(0.0, 0.9))
    c_opt = torch.optim.AdamW(critic.parameters(), lr=lr, betas=(0.0, 0.9))

    critic_steps = int(gan_cfg.get("critic_steps", 3))
    gp_weight = float(gan_cfg.get("gradient_penalty_weight", 20.0))
    smooth_weight = float(gan_cfg.get("smoothness_weight", 0.001))
    moment_weight = float(gan_cfg.get("moment_weight", 1.0))
    critic_l2_penalty = float(gan_cfg.get("critic_l2_penalty", 0.001))
    critic_grad_clip = float(gan_cfg.get("critic_grad_clip", 5.0))
    gen_grad_clip = float(gan_cfg.get("generator_grad_clip", 5.0))

    pinn_cfg = gan_cfg.get("pinn", {})
    centers = list(pinn_cfg.get("tracked_centers_nm", [1599.0]))
    nominal_thickness = float(pinn_cfg.get("wall_thickness_um", 26.5))
    pinn_calibration = calibrate_antiresonance_prior(
        centers,
        reference_temperature_c=float(np.median(bundle.y[train_idx, 0])),
        reference_salinity_ppt=float(np.median(bundle.y[train_idx, 1])),
        nominal_wall_thickness_um=nominal_thickness,
        candidate_orders=range(
            int(pinn_cfg.get("candidate_order_min", 16)),
            int(pinn_cfg.get("candidate_order_max", 22)) + 1,
        ),
        fixed_point_steps=int(pinn_cfg.get("fixed_point_steps", 12)),
    )
    orders = tuple(pinn_calibration["orders"])
    calibrated_thickness = float(pinn_calibration["wall_thickness_um"])
    strict_active = (
        pinn_calibration["max_center_error_nm"] <= float(pinn_cfg.get("max_calibration_error_nm", 5.0))
        and abs(pinn_calibration["nominal_thickness_deviation_um"])
        <= float(pinn_cfg.get("max_nominal_thickness_deviation_um", 2.0))
    )
    strict_weight = float(pinn_cfg.get("strict_weight", 0.15)) if strict_active else 0.0
    pinn_calibration["strict_active"] = bool(strict_active)
    pinn_calibration["effective_strict_weight"] = strict_weight
    write_json(output_dir / "pinn_calibration.json", pinn_calibration)
    print(f"[PINN] orders={list(orders)} wall={calibrated_thickness:.4f} um strict_active={strict_active}")

    physics = AntiResonancePINN(
        AntiResonanceConfig(
            wall_thickness_um=calibrated_thickness,
            resonance_orders=orders,
            salinity_to_percent=float(pinn_cfg.get("salinity_to_percent", 0.1)),
            max_thickness_correction_um=float(pinn_cfg.get("max_thickness_correction_um", 0.5)),
            max_cladding_index_correction=float(pinn_cfg.get("max_cladding_index_correction", 0.005)),
            fixed_point_steps=int(pinn_cfg.get("fixed_point_steps", 12)),
        )
    ).to(device)
    half_window_nm = float(pinn_cfg.get("half_window_nm", 35.0))
    soft_coefficients = torch.from_numpy(
        _fit_empirical_soft_guide(
            bundle.x_raw_dbm[train_idx], bundle.y[train_idx], bundle.wavelength_nm, centers, half_window_nm
        )
    ).to(device=device, dtype=torch.float32)
    wavelength_grid = torch.as_tensor(bundle.wavelength_nm, device=device, dtype=torch.float32)
    g_opt.add_param_group({"params": physics.parameters()})

    soft_weight = float(pinn_cfg.get("empirical_soft_weight", 0.10))
    strict_scale = float(pinn_cfg.get("strict_scale_nm", 10.0))
    soft_scale = float(pinn_cfg.get("soft_scale_nm", 10.0))
    epochs = int(gan_cfg.get("epochs", 300))

    for epoch in range(1, epochs + 1):
        c_losses, g_losses = [], []
        for batch in loader:
            real = batch["x"].to(device)
            cond = batch["y"].to(device)
            for _ in range(critic_steps):
                z = torch.randn(real.shape[0], latent_dim, device=device)
                fake = generator(z, cond).detach()
                c_real = critic(real, cond)
                c_fake = critic(fake, cond)
                c_loss = (
                    c_fake.mean()
                    - c_real.mean()
                    + gp_weight * gradient_penalty(critic, real, fake, cond)
                    + critic_l2_penalty * 0.5 * (c_real.pow(2).mean() + c_fake.pow(2).mean())
                )
                c_opt.zero_grad()
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), critic_grad_clip)
                c_opt.step()

            z = torch.randn(real.shape[0], latent_dim, device=device)
            fake = generator(z, cond)
            fake_raw = (fake * spectrum_std_t + spectrum_mean_t) @ pca_components_t + pca_mean_t
            raw_cond = cond * cond_std_t + cond_mean_t
            observed = soft_trough_locations(fake_raw, wavelength_grid, centers, half_window_nm=half_window_nm)
            strict_loss = antiresonance_trough_loss(
                observed, physics.predicted_troughs_nm(raw_cond[:, 0], raw_cond[:, 1]), scale_nm=strict_scale
            )
            soft_loss = antiresonance_trough_loss(
                observed, _empirical_soft_targets(raw_cond, soft_coefficients), scale_nm=soft_scale
            )
            g_loss = (
                -critic(fake, cond).mean()
                + smooth_weight * smoothness_loss(fake_raw)
                + moment_weight * _moment_matching_loss(fake, real)
                + strict_weight * strict_loss
                + soft_weight * soft_loss
            )
            g_opt.zero_grad()
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), gen_grad_clip)
            g_opt.step()
            c_losses.append(float(c_loss.detach().cpu()))
            g_losses.append(float(g_loss.detach().cpu()))

        if epoch % 50 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"[GAN] epoch={epoch}/{epochs} critic={np.mean(c_losses):.6f} "
                f"generator={np.mean(g_losses):.6f}"
            )

    torch.save(
        {
            "generator": generator.state_dict(),
            "critic": critic.state_dict(),
            "physics_pinn": physics.state_dict(),
            "empirical_soft_coefficients": soft_coefficients.detach().cpu(),
            "condition_mean": condition_mean,
            "condition_std": condition_std,
            "spectrum_mean": spectrum_mean,
            "spectrum_std": spectrum_std,
            "pca_components": pca_components,
            "pca_mean": pca_mean,
        },
        output_dir / "gan_final.pt",
    )
    print(f"[GAN] saved checkpoint to {output_dir / 'gan_final.pt'}")


def generate_gan_stage(
    config_path: Path, checkpoint_path: Path, output_path: Path, n_synthetic: int | None = None
) -> None:
    config = load_config(config_path)
    seed = _resolve_run_seed(config)
    set_seed(seed)
    bundle = load_spectrum_bundle(config)
    gan_cfg = config.get("gan", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    latent_dim = int(gan_cfg.get("latent_dim", 64))
    pca_components = torch.as_tensor(checkpoint["pca_components"], device=device, dtype=torch.float32)
    pca_mean = torch.as_tensor(checkpoint["pca_mean"], device=device, dtype=torch.float32)
    generator = ConditionalVectorGenerator(latent_dim, 2, int(pca_components.shape[0])).to(device)
    generator.load_state_dict(checkpoint["generator"], strict=True)
    generator.eval()

    n = n_synthetic or int(gan_cfg.get("n_synthetic", 5000))
    batch_size = int(gan_cfg.get("sample_batch_size", 64))
    rng = np.random.default_rng(seed + 30000)
    train_idx, _, _ = _split_indices(len(bundle.y), config, seed)
    y = rng.uniform(bundle.y[train_idx].min(axis=0), bundle.y[train_idx].max(axis=0), size=(n, 2)).astype(
        np.float32
    )
    cond_mean = np.asarray(checkpoint["condition_mean"], dtype=np.float32)
    cond_std = np.asarray(checkpoint["condition_std"], dtype=np.float32)
    spectrum_mean = torch.as_tensor(checkpoint["spectrum_mean"], device=device, dtype=torch.float32)
    spectrum_std = torch.as_tensor(checkpoint["spectrum_std"], device=device, dtype=torch.float32)

    x_parts = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            raw_y = y[start : start + batch_size]
            cond = torch.from_numpy((raw_y - cond_mean) / cond_std).to(device)
            z = torch.randn(len(raw_y), latent_dim, device=device)
            gen_rep = generator(z, cond) * spectrum_std + spectrum_mean
            x_parts.append((gen_rep @ pca_components + pca_mean).cpu().numpy().astype(np.float32))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, x_raw=np.concatenate(x_parts), y=y)
    print(f"[Generate] saved {n} synthetic spectra to {output_path}")


def pretrain_moe_stage(config_path: Path, output_dir: Path) -> None:
    config = load_config(config_path)
    seed = _resolve_run_seed(config)
    set_seed(seed)
    ensure_dir(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pretrain] device={device}")

    bundle = load_spectrum_bundle(config)
    train_idx, val_idx, test_idx = _split_indices(len(bundle.y), config, seed)
    print(f"[Data] train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    feat_cfg = config.get("features", {})
    physics, feature_names = extract_physics_features(
        bundle.x_raw_dbm,
        bundle.wavelength_nm,
        num_dips=int(feat_cfg.get("num_dips", 6)),
        num_bands=int(feat_cfg.get("num_bands", 8)),
        tracked_centers_nm=feat_cfg.get("tracked_centers_nm", [1599.0]),
        tracked_half_window_nm=float(feat_cfg.get("tracked_half_window_nm", 35.0)),
    )
    phys_mean, phys_std = fit_feature_standardizer(physics[train_idx])
    phys_val = apply_feature_standardizer(physics[val_idx], phys_mean, phys_std)
    trough_indices = [
        i for i, n in enumerate(feature_names) if n.startswith("tracked_dip_") and n.endswith("_wavelength_nm")
    ]

    pca_cfg = config.get("pca", {})
    reducer = SpectralPCAReducer(
        n_components=pca_cfg.get("n_components"),
        variance_threshold=float(pca_cfg.get("variance_threshold", 0.99)),
    ).fit(bundle.x_raw_dbm[train_idx])
    reducer.save(output_dir / "pca_reducer.npz")
    k = reducer.n_components_selected_
    ev = reducer.explained_variance_at_k(k)
    print(f"[PCA] k={k}, explained_variance={ev:.4f}")

    (z_train_norm, z_val_norm, _), z_mean, z_std = _standardize_arrays(
        reducer.transform(bundle.x_raw_dbm[train_idx]),
        reducer.transform(bundle.x_raw_dbm[val_idx]),
        reducer.transform(bundle.x_raw_dbm[test_idx]),
    )
    (_, y_val_norm, _), y_mean, y_std = _standardize_arrays(
        bundle.y[train_idx], bundle.y[val_idx], bundle.y[test_idx]
    )
    np.savez(
        output_dir / "normalization.npz",
        z_mean=z_mean,
        z_std=z_std,
        y_mean=y_mean,
        y_std=y_std,
        phys_mean=phys_mean,
        phys_std=phys_std,
    )

    pretrain_cfg = config.get("pretrain", {})
    syn_path = _resolve_repo_path(pretrain_cfg.get("gan_synthetic_path", "outputs/gan/gan_synthetic.npz"))
    payload = np.load(syn_path, allow_pickle=False)
    x_synth_raw = np.asarray(payload["x_raw"], dtype=np.float32)
    y_synth_raw = np.asarray(payload["y"], dtype=np.float32)
    z_synth_norm = ((reducer.transform(x_synth_raw) - z_mean) / z_std).astype(np.float32)
    phys_synth_raw, _ = extract_physics_features(
        x_synth_raw,
        bundle.wavelength_nm,
        num_dips=int(feat_cfg.get("num_dips", 6)),
        num_bands=int(feat_cfg.get("num_bands", 8)),
        tracked_centers_nm=feat_cfg.get("tracked_centers_nm", [1599.0]),
        tracked_half_window_nm=float(feat_cfg.get("tracked_half_window_nm", 35.0)),
    )
    phys_synth = apply_feature_standardizer(phys_synth_raw, phys_mean, phys_std)

    gate_cfg = pretrain_cfg.get("synthetic_quality_gate", {}) or {}
    cmi_cfg = gate_cfg.get("cmi_pcqd_selector", {}) or {}
    calibrator = fit_forward_trough_calibrator(bundle.y[train_idx], physics[train_idx], feature_names)
    obs_wl = phys_synth_raw[:, trough_indices]
    exp_wl = predict_forward_troughs(y_synth_raw, calibrator["coefficients"])
    per_sample_mae = np.mean(np.abs(obs_wl - exp_wl), axis=1)
    manifold_radius, nearest = compute_manifold_distances(
        z_train_norm,
        z_synth_norm,
        manifold_percentile=float(gate_cfg.get("manifold_percentile", 95.0)),
    )

    report = select_cmi_pcqd(
        F_real=physics[train_idx].astype(np.float64),
        y_real=bundle.y[train_idx].astype(np.float64),
        z_real_norm=z_train_norm.astype(np.float64),
        F_syn=phys_synth.astype(np.float64),
        y_syn=y_synth_raw.astype(np.float64),
        z_syn_norm=z_synth_norm.astype(np.float64),
        trough_mae_syn_nm=per_sample_mae.astype(np.float64),
        nearest_manifold_dist_syn=nearest.astype(np.float64),
        manifold_radius=manifold_radius,
        max_conditional_trough_mae_nm=float(cmi_cfg.get("soft_trough_mae_nm", 8.0)),
        hard_reject_trough_mae_nm=float(cmi_cfg.get("hard_reject_trough_mae_nm", 16.0)),
        target_count=int(gate_cfg.get("target_accepted_samples", 2000)),
        min_accepted_samples=int(gate_cfg.get("min_accepted_samples", 1200)),
        condition_bins=tuple(cmi_cfg.get("condition_bins", [4, 6])),
        diversity_weight=float(cmi_cfg.get("diversity_weight", 0.45)),
        min_per_nonempty_bin=int(cmi_cfg.get("min_per_nonempty_bin", 100)),
        knn_k=int(cmi_cfg.get("knn_k", 7)),
        tau_quantile=float(cmi_cfg.get("tau_quantile", 0.75)),
        w_phys=float(cmi_cfg.get("w_phys", 0.15)),
        w_manifold=float(cmi_cfg.get("w_manifold", 0.10)),
        w_temp=float(cmi_cfg.get("w_temp", 0.20)),
        w_sal=float(cmi_cfg.get("w_sal", 0.55)),
        confidence_clip=tuple(cmi_cfg.get("confidence_clip", [0.25, 2.0])),
    )
    order = np.argsort(report.selected_idx)
    sel_idx = report.selected_idx[order]
    sample_weight = report.confidence[order].astype(np.float32)
    sample_weight = (sample_weight / max(float(sample_weight.mean()), 1e-8)).astype(np.float32)
    x_synth_raw = x_synth_raw[sel_idx]
    y_synth_norm = ((y_synth_raw[sel_idx] - y_mean) / y_std).astype(np.float32)
    z_synth_norm = z_synth_norm[sel_idx]
    phys_synth = phys_synth[sel_idx]
    n_synthetic = len(sel_idx)
    write_json(output_dir / "pcst_selection.json", report.audit)
    print(f"[PCST] selected {n_synthetic}/{len(payload['x_raw'])} synthetic spectra (ESS={report.audit['effective_sample_size']:.1f})")

    train_loader = DataLoader(
        PCASpectralDataset(z_synth_norm, phys_synth, y_synth_norm, x_synth_raw, sample_weight),
        batch_size=int(pretrain_cfg.get("batch_size", 32)),
        shuffle=True,
        drop_last=True,
    )

    moe_cfg = config.get("heterogeneous_moe", {})
    model = HeterogeneousMoE(
        pca_dim=z_synth_norm.shape[1],
        phys_dim=phys_synth.shape[1],
        trough_indices=trough_indices,
        expert_out_dim=int(moe_cfg.get("expert_out_dim", 64)),
        hidden_dim=int(moe_cfg.get("hidden_dim", 128)),
        top_k=int(moe_cfg.get("top_k", 2)),
        dropout=float(moe_cfg.get("dropout", 0.15)),
        head_hidden_dim=int(moe_cfg.get("head_hidden_dim", 64)),
        temp_context_out_dim=int(moe_cfg.get("temp_context_out_dim", 64)),
        condition_film_cfg=moe_cfg.get("condition_film"),
        physics_heads_cfg=moe_cfg.get("physics_heads"),
        hsg_cfg=moe_cfg.get("hsg"),
        mamba_cfg=moe_cfg.get("mamba"),
    ).to(device)

    temp_w = float(pretrain_cfg.get("temperature_weight", 3.5))
    sal_w = float(pretrain_cfg.get("salinity_weight", 1.0))
    bal_w = float(pretrain_cfg.get("load_balance_weight", 0.01))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(pretrain_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(pretrain_cfg.get("weight_decay", 2e-4)),
    )
    epochs = int(pretrain_cfg.get("epochs", 150))
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            z = batch["z"].to(device)
            phy = batch["physics"].to(device)
            y = batch["y"].to(device)
            w = batch["sample_weight"].to(device).view(-1, 1)
            raw = batch["raw"].to(device)
            out = model(z, phy, raw)
            pred = out["prediction"]
            loss_t = torch.mean(((pred[:, 0:1] - y[:, 0:1]) ** 2) * w)
            loss_s = torch.mean(((pred[:, 1:2] - y[:, 1:2]) ** 2) * w)
            loss = temp_w * loss_t + sal_w * loss_s + bal_w * _load_balance_loss(out["route_weights"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        avg_loss = float(np.mean(epoch_losses))
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({"model": model.state_dict(), "moe_cfg": moe_cfg}, output_dir / "pretrained_moe_best.pt")
        if epoch % 30 == 0 or epoch == epochs:
            print(f"[Pretrain] epoch={epoch}/{epochs} loss={avg_loss:.6f} best={best_loss:.6f}")

    ckpt = torch.load(output_dir / "pretrained_moe_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    val_loader = DataLoader(
        PCASpectralDataset(z_val_norm, phys_val, y_val_norm, bundle.x_raw_dbm[val_idx]),
        batch_size=32,
        shuffle=False,
    )
    y_preds, y_trues = [], []
    with torch.no_grad():
        for batch in val_loader:
            out = model(batch["z"].to(device), batch["physics"].to(device), batch["raw"].to(device))
            y_preds.append(out["prediction"].cpu().numpy())
            y_trues.append(batch["y"].numpy())
    metrics = regression_metrics(
        np.concatenate(y_trues) * y_std + y_mean,
        np.concatenate(y_preds) * y_std + y_mean,
        bundle.target_names,
    )
    write_json(
        output_dir / "pretrain_metrics.json",
        {
            "val_metrics": metrics,
            "pca_k": k,
            "pca_explained_variance": ev,
            "n_synthetic": n_synthetic,
            "trough_indices": trough_indices,
        },
    )
    print(f"[Pretrain] complete (best_loss={best_loss:.6f}) -> {output_dir}")


class AdaptiveMTLBalancer:
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.0,
        gamma: float = 0.5,
        ema_span: int = 10,
        min_weight: float = 0.25,
        prior_lambda_T: float = 0.5,
        prior_strength: float = 0.3,
        min_weight_S: float = 0.25,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.ema_alpha = 2.0 / (ema_span + 1)
        self.min_weight_T = float(min_weight)
        self.min_weight_S = float(min_weight_S)
        self.prior_lambda_T = float(prior_lambda_T)
        self.prior_strength = float(prior_strength)
        self.L_ema: list[float | None] = [None, None]
        self.L_prev_norm: list[float | None] = [None, None]
        self.lambda_T = self.prior_lambda_T
        self.lambda_S = 1.0 - self.prior_lambda_T
        self.history: list[dict] = []

    def update(self, L_T: float, L_S: float, C_epoch: float, epoch: int = 0) -> tuple[float, float]:
        for i, L in enumerate([L_T, L_S]):
            self.L_ema[i] = L if self.L_ema[i] is None else self.ema_alpha * L + (1.0 - self.ema_alpha) * self.L_ema[i]
        L_T_norm = L_T / max(self.L_ema[0], 1e-8)
        L_S_norm = L_S / max(self.L_ema[1], 1e-8)
        dL_T = abs(L_T_norm - (self.L_prev_norm[0] if self.L_prev_norm[0] is not None else L_T_norm)) if self.beta > 0 else 0.0
        dL_S = abs(L_S_norm - (self.L_prev_norm[1] if self.L_prev_norm[1] is not None else L_S_norm)) if self.beta > 0 else 0.0
        self.L_prev_norm = [L_T_norm, L_S_norm]

        S_T = self.alpha * L_T_norm + self.beta * dL_T
        S_S = self.alpha * L_S_norm + self.beta * dL_S
        lambda_T_adapt = S_T / (S_T + S_S + 1e-8)
        lambda_T_raw = self.prior_strength * self.prior_lambda_T + (1.0 - self.prior_strength) * lambda_T_adapt
        C = float(max(0.0, C_epoch))
        lambda_T = (1.0 - self.gamma * C) * lambda_T_raw + self.gamma * C * self.prior_lambda_T
        lambda_T = max(self.min_weight_T, min(1.0 - self.min_weight_S, lambda_T))
        self.lambda_T = lambda_T
        self.lambda_S = 1.0 - lambda_T
        self.history.append(
            {"epoch": epoch, "lambda_T": self.lambda_T, "lambda_S": self.lambda_S, "C": C, "L_T": L_T, "L_S": L_S}
        )
        return self.lambda_T, self.lambda_S


def _load_pretrained_moe(pretrain_dir: Path, device: torch.device):
    norm = np.load(pretrain_dir / "normalization.npz")
    reducer = SpectralPCAReducer.load(pretrain_dir / "pca_reducer.npz")
    with (pretrain_dir / "pretrain_metrics.json").open("r", encoding="utf-8") as f:
        trough_indices = json.load(f)["trough_indices"]
    ckpt = torch.load(pretrain_dir / "pretrained_moe_best.pt", map_location=device, weights_only=False)
    moe_cfg = ckpt["moe_cfg"]
    model = HeterogeneousMoE(
        pca_dim=int(norm["z_mean"].shape[1]),
        phys_dim=int(norm["phys_mean"].shape[1]),
        trough_indices=trough_indices,
        expert_out_dim=int(moe_cfg.get("expert_out_dim", 64)),
        hidden_dim=int(moe_cfg.get("hidden_dim", 128)),
        top_k=int(moe_cfg.get("top_k", 2)),
        dropout=float(moe_cfg.get("dropout", 0.15)),
        head_hidden_dim=int(moe_cfg.get("head_hidden_dim", 64)),
        temp_context_out_dim=int(moe_cfg.get("temp_context_out_dim", 64)),
        condition_film_cfg=moe_cfg.get("condition_film"),
        physics_heads_cfg=moe_cfg.get("physics_heads"),
        hsg_cfg=moe_cfg.get("hsg"),
        mamba_cfg=moe_cfg.get("mamba"),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    artifacts = {
        "reducer": reducer,
        "z_mean": norm["z_mean"],
        "z_std": norm["z_std"],
        "y_mean": norm["y_mean"],
        "y_std": norm["y_std"],
        "phys_mean": norm["phys_mean"],
        "phys_std": norm["phys_std"],
    }
    return model, artifacts, trough_indices


def finetune_adapter_stage(
    config_path: Path, pretrain_dir: Path, output_dir: Path, epochs_override: int | None = None
) -> None:
    config = load_config(config_path)
    seed = _resolve_run_seed(config)
    set_seed(seed)
    ensure_dir(output_dir)

    adapter_cfg = config.get("adapter", {})
    bottleneck_dim = int(adapter_cfg.get("bottleneck_dim", 8))
    adapter_dropout = float(adapter_cfg.get("dropout", 0.15))
    adapter_scale = float(adapter_cfg.get("scale", 1.0))
    exclude_modules = list(
        adapter_cfg.get("exclude_modules", ["temperature_head", "salinity_head", "temp_encoder.proj"])
    )

    ft_cfg = config.get("adapter_finetune", {})
    epochs = epochs_override if epochs_override is not None else int(ft_cfg.get("epochs", 500))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Adapter] device={device} bottleneck={bottleneck_dim} scale={adapter_scale}")

    bundle = load_spectrum_bundle(config)
    train_idx, val_idx, test_idx = _split_indices(len(bundle.y), config, seed)
    print(f"[Data] finetune train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    model, artifacts, trough_indices = _load_pretrained_moe(pretrain_dir, device)
    moe_cfg = config.get("heterogeneous_moe", {})
    reducer = artifacts["reducer"]
    z_mean, z_std = artifacts["z_mean"], artifacts["z_std"]
    y_mean, y_std = artifacts["y_mean"], artifacts["y_std"]
    phys_mean, phys_std = artifacts["phys_mean"], artifacts["phys_std"]

    feat_cfg = config.get("features", {})
    physics, _ = extract_physics_features(
        bundle.x_raw_dbm,
        bundle.wavelength_nm,
        num_dips=int(feat_cfg.get("num_dips", 6)),
        num_bands=int(feat_cfg.get("num_bands", 8)),
        tracked_centers_nm=feat_cfg.get("tracked_centers_nm", [1599.0]),
        tracked_half_window_nm=float(feat_cfg.get("tracked_half_window_nm", 35.0)),
    )
    phys_train = apply_feature_standardizer(physics[train_idx], phys_mean, phys_std)
    phys_val = apply_feature_standardizer(physics[val_idx], phys_mean, phys_std)
    phys_test = apply_feature_standardizer(physics[test_idx], phys_mean, phys_std)

    z_train = (reducer.transform(bundle.x_raw_dbm[train_idx]) - z_mean) / z_std
    z_val = (reducer.transform(bundle.x_raw_dbm[val_idx]) - z_mean) / z_std
    z_test = (reducer.transform(bundle.x_raw_dbm[test_idx]) - z_mean) / z_std

    y_train_s = apply_feature_standardizer(bundle.y[train_idx], y_mean, y_std)
    y_val_s = apply_feature_standardizer(bundle.y[val_idx], y_mean, y_std)
    y_test_s = apply_feature_standardizer(bundle.y[test_idx], y_mean, y_std)

    apply_adapter_to_model(
        model,
        bottleneck_dim=bottleneck_dim,
        dropout=adapter_dropout,
        scale=adapter_scale,
        exclude_modules=exclude_modules,
    )
    freeze_non_adapter(model)
    trainable_filters = list(
        ft_cfg.get("trainable_name_filters", ["temperature_head", "salinity_head", "temp_encoder"])
    )
    for name, param in model.named_parameters():
        if any(pattern in name for pattern in trainable_filters):
            param.requires_grad_(True)

    stats = count_parameters(model)
    print(
        f"[Params] total={stats['total']:,}, trainable={stats['trainable']:,} "
        f"({100.0 * stats['trainable'] / stats['total']:.2f}%)"
    )

    bs = int(ft_cfg.get("batch_size", 16))
    train_loader = DataLoader(
        PCASpectralDataset(z_train, phys_train, y_train_s, bundle.x_raw_dbm[train_idx]),
        batch_size=bs,
        shuffle=True,
    )
    val_loader = DataLoader(
        PCASpectralDataset(z_val, phys_val, y_val_s, bundle.x_raw_dbm[val_idx]),
        batch_size=bs,
        shuffle=False,
    )
    test_loader = DataLoader(
        PCASpectralDataset(z_test, phys_test, y_test_s, bundle.x_raw_dbm[test_idx]),
        batch_size=bs,
        shuffle=False,
    )

    bal_w = float(ft_cfg.get("load_balance_weight", 0.005))
    mtl_balancer = AdaptiveMTLBalancer(
        alpha=float(ft_cfg.get("mtl_alpha", 1.0)),
        beta=float(ft_cfg.get("mtl_beta", 0.0)),
        gamma=float(ft_cfg.get("mtl_gamma", 0.5)),
        ema_span=int(ft_cfg.get("mtl_ema_span", 10)),
        min_weight=float(ft_cfg.get("mtl_min_weight", 0.25)),
        prior_lambda_T=float(ft_cfg.get("mtl_prior_lambda_T", 0.5)),
        prior_strength=float(ft_cfg.get("mtl_prior_strength", 0.3)),
        min_weight_S=float(ft_cfg.get("mtl_min_weight_S", 0.25)),
    )

    sel_temp_w = float(ft_cfg.get("selection_temperature_weight", 1.5))
    sel_sal_w = float(ft_cfg.get("selection_salinity_weight", 1.0))
    ssl_weight = float(ft_cfg.get("ssl_consistency_weight", 0.08))
    ssl_noise_std = float(ft_cfg.get("ssl_noise_std", 0.05))
    ssl_warmup = int(ft_cfg.get("ssl_warmup_epochs", 30))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    base_lr = float(ft_cfg.get("learning_rate", 3e-4))
    optimizer = torch.optim.AdamW(
        trainable_params, lr=base_lr, weight_decay=float(ft_cfg.get("weight_decay", 5e-3))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=int(ft_cfg.get("scheduler_T0", 400)),
        T_mult=int(ft_cfg.get("scheduler_T_mult", 2)),
        eta_min=base_lr * 0.001,
    )
    lr_warmup_epochs = int(ft_cfg.get("lr_warmup_epochs", 15))
    warmup_start_factor = float(ft_cfg.get("lr_warmup_start_factor", 0.1))
    if lr_warmup_epochs > 0:
        for group in optimizer.param_groups:
            group["lr"] = base_lr * warmup_start_factor

    patience = int(ft_cfg.get("early_stop_patience", 100))
    early_stop_warmup = int(ft_cfg.get("early_stop_warmup_epochs", 50))
    val_ema_alpha = float(ft_cfg.get("val_ema_alpha", 0.3))
    ema_decay = float(ft_cfg.get("ema_decay", 0.99))
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def _update_ema() -> None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v.detach())

    def _ssl_consistency(pred_clean, z, phy, raw):
        z2 = z + torch.randn_like(z) * ssl_noise_std
        phy2 = phy + torch.randn_like(phy) * ssl_noise_std
        raw2 = raw + torch.randn_like(raw) * ssl_noise_std
        return torch.mean((pred_clean - model(z2, phy2, raw2)["prediction"]) ** 2)

    best_val = float("inf")
    best_epoch = 0
    stale = 0
    val_ema = None

    for epoch in range(1, epochs + 1):
        if lr_warmup_epochs > 0 and epoch <= lr_warmup_epochs:
            progress = float(epoch - 1) / float(max(1, lr_warmup_epochs - 1))
            factor = warmup_start_factor + (1.0 - warmup_start_factor) * progress
            for group in optimizer.param_groups:
                group["lr"] = base_lr * factor

        model.train()
        train_losses, lT_buf, lS_buf, c_buf = [], [], [], []
        ssl_active = ssl_weight > 0 and epoch > ssl_warmup

        for batch in train_loader:
            z = batch["z"].to(device)
            phy = batch["physics"].to(device)
            y = batch["y"].to(device)
            raw = batch["raw"].to(device)
            out = model(z, phy, raw)
            pred = out["prediction"]
            loss_t = torch.mean((pred[:, 0:1] - y[:, 0:1]) ** 2)
            loss_s = torch.mean((pred[:, 1:2] - y[:, 1:2]) ** 2)
            bal_loss = _load_balance_loss(out["route_weights"])
            ssl_half = 0.5 * ssl_weight * _ssl_consistency(pred, z, phy, raw) if ssl_active else torch.zeros((), device=device)

            lT, lS = mtl_balancer.lambda_T, mtl_balancer.lambda_S
            optimizer.zero_grad()
            (loss_t + ssl_half).backward(retain_graph=True)
            gT = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]
            optimizer.zero_grad()
            (loss_s + ssl_half).backward(retain_graph=True)
            gS = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]
            optimizer.zero_grad()
            (bal_w * bal_loss).backward()
            gB = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable_params]
            optimizer.zero_grad()

            gT_f = torch.cat([g.reshape(-1) for g in gT])
            gS_f = torch.cat([g.reshape(-1) for g in gS])
            gB_f = torch.cat([g.reshape(-1) for g in gB])
            cos_ts = torch.dot(gT_f, gS_f) / (gT_f.norm() * gS_f.norm() + 1e-8)
            c_buf.append(float(max(0.0, -cos_ts.item())))
            if cos_ts.item() < 0:
                gT_0, gS_0 = gT_f.clone(), gS_f.clone()
                gT_f = gT_0 - (torch.dot(gT_0, gS_0) / (gS_0.norm() ** 2 + 1e-8)) * gS_0
                gS_f = gS_0 - (torch.dot(gS_0, gT_0) / (gT_0.norm() ** 2 + 1e-8)) * gT_0
            gc = lT * gT_f + lS * gS_f + gB_f
            offset = 0
            for p in trainable_params:
                sz = p.numel()
                p.grad = gc[offset : offset + sz].reshape(p.shape).clone()
                offset += sz
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            train_losses.append(lT * float(loss_t.item()) + lS * float(loss_s.item()) + bal_w * float(bal_loss.item()))
            lT_buf.append(float(loss_t.item()))
            lS_buf.append(float(loss_s.item()))
            _update_ema()

        mtl_balancer.update(float(np.mean(lT_buf)), float(np.mean(lS_buf)), float(np.mean(c_buf)), epoch=epoch)
        if lr_warmup_epochs <= 0 or epoch > lr_warmup_epochs:
            scheduler.step()

        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=False)
        model.eval()
        val_abs = []
        with torch.no_grad():
            for batch in val_loader:
                pred = model(batch["z"].to(device), batch["physics"].to(device), batch["raw"].to(device))["prediction"]
                val_abs.append(torch.abs(pred - batch["y"].to(device)).cpu().numpy())
        model.load_state_dict(backup, strict=False)

        mae_vec = np.concatenate(val_abs, axis=0).mean(axis=0)
        val_avg = float(sel_temp_w * mae_vec[0] + sel_sal_w * mae_vec[1])
        val_ema = val_avg if val_ema is None else val_ema_alpha * val_avg + (1.0 - val_ema_alpha) * val_ema

        past_warmup = (lr_warmup_epochs == 0) or (epoch > lr_warmup_epochs)
        if (past_warmup or epoch == epochs) and val_ema < best_val:
            best_val = val_ema
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": {k: v.detach().clone() for k, v in ema_state.items()},
                    "bottleneck_dim": bottleneck_dim,
                    "trough_indices": trough_indices,
                    "moe_cfg": moe_cfg,
                },
                output_dir / "best_adapter.pt",
            )
        elif past_warmup:
            stale += 1
            if epoch >= early_stop_warmup and stale >= patience:
                print(f"[Adapter] early stop at epoch={epoch} (best={best_val:.5f}@{best_epoch})")
                break

        if epoch % 30 == 0 or epoch == epochs:
            h = mtl_balancer.history[-1]
            print(
                f"[Adapter] epoch={epoch:>4}/{epochs} train={np.mean(train_losses):.5f} "
                f"val={val_avg:.5f} ema={val_ema:.5f} best={best_val:.5f}@ep{best_epoch} "
                f"wT={h['lambda_T']:.3f} wS={h['lambda_S']:.3f} C={h['C']:.3f}"
            )

    ckpt = torch.load(output_dir / "best_adapter.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["ema"], strict=False)
    model.eval()

    def _eval_split(loader, name: str):
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                out = model(batch["z"].to(device), batch["physics"].to(device), batch["raw"].to(device))
                preds.append(out["prediction"].cpu().numpy())
                trues.append(batch["y"].numpy())
        pred = np.concatenate(preds) * y_std + y_mean
        true = np.concatenate(trues) * y_std + y_mean
        m = regression_metrics(true, pred, bundle.target_names)
        print(f"[Eval - {name}] {m}")
        return m, pred, true

    metrics_val, y_pred_val, y_true_val = _eval_split(val_loader, "val")
    metrics_test, y_pred_test, y_true_test = _eval_split(test_loader, "test")

    base_info = {
        "adapter_bottleneck_dim": bottleneck_dim,
        "param_stats": stats,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "ema_decay": ema_decay,
    }
    write_json(output_dir / "metrics_val.json", {**base_info, "metrics": metrics_val, "evaluation_split": "val"})
    write_json(output_dir / "metrics_test.json", {**base_info, "metrics": metrics_test, "evaluation_split": "test"})
    write_json(output_dir / "mtl_conflict_history.json", {"history": mtl_balancer.history})

    for idx_arr, pred_arr, true_arr, fname in [
        (test_idx, y_pred_test, y_true_test, "predictions.csv"),
        (val_idx, y_pred_val, y_true_val, "predictions_val.csv"),
    ]:
        df = bundle.labels.iloc[idx_arr].copy()
        df["temperature_true"] = true_arr[:, 0]
        df["salinity_true"] = true_arr[:, 1]
        df["temperature_pred"] = pred_arr[:, 0]
        df["salinity_pred"] = pred_arr[:, 1]
        df.to_csv(output_dir / fname, index=False, encoding="utf-8-sig")

    print(f"[Adapter] complete -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PWT-CMMoE pipeline.")
    parser.add_argument(
        "--stage",
        choices=("all", "gan", "generate", "pretrain", "finetune"),
        default="all",
        help="Training stage to run (default: all).",
    )
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--pretrain-dir", default=None, help="Override pretrain output directory.")
    parser.add_argument("--adapter-dir", default=None, help="Override adapter output directory.")
    parser.add_argument("--checkpoint", default=None, help="GAN checkpoint for --stage generate.")
    parser.add_argument("--output", default=None, help="Output .npz path for --stage generate.")
    parser.add_argument("--n-synthetic", type=int, default=None, help="Override synthetic count.")
    parser.add_argument("--epochs", type=int, default=None, help="Override adapter finetune epochs.")
    args = parser.parse_args()

    cfg_path = _resolve_repo_path(args.config)
    cfg = load_config(cfg_path)
    gan_dir = _resolve_repo_path(cfg.get("gan", {}).get("output_dir", "outputs/gan"))
    pretrain_dir = _resolve_repo_path(args.pretrain_dir or cfg.get("pretrain", {}).get("output_dir", "outputs/pretrain"))
    adapter_dir = _resolve_repo_path(args.adapter_dir or cfg.get("adapter_finetune", {}).get("output_dir", "outputs/adapter"))
    gan_ckpt = _resolve_repo_path(args.checkpoint or (gan_dir / "gan_final.pt"))
    gan_syn = _resolve_repo_path(args.output or cfg.get("pretrain", {}).get("gan_synthetic_path", gan_dir / "gan_synthetic.npz"))

    if args.stage in ("all", "gan"):
        train_gan_stage(cfg_path)
    if args.stage in ("all", "generate"):
        generate_gan_stage(cfg_path, gan_ckpt, gan_syn, n_synthetic=args.n_synthetic)
    if args.stage in ("all", "pretrain"):
        pretrain_moe_stage(cfg_path, pretrain_dir)
    if args.stage in ("all", "finetune"):
        finetune_adapter_stage(cfg_path, pretrain_dir, adapter_dir, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
