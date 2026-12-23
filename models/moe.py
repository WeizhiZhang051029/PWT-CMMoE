from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralTempEncoder(nn.Module):
    def __init__(self, out_dim: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=63, stride=8, padding=31),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 16),
            nn.GELU(),
            nn.Linear(16, 64),
            nn.Sigmoid(),
        )
        self.pool_avg = nn.AdaptiveAvgPool1d(1)
        self.pool_max = nn.AdaptiveMaxPool1d(1)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(128),
            nn.Linear(128, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1))
        h = h * self.se(h).unsqueeze(-1)
        h = torch.cat([self.pool_avg(h).squeeze(-1), self.pool_max(h).squeeze(-1)], dim=-1)
        return self.proj(h)


class MLPExpert(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out(h)


class RawSpectrumCNNExpert(nn.Module):
    def __init__(
        self, out_dim: int, spectral_length: int = 2048, channels: int = 32, dropout: float = 0.15
    ) -> None:
        super().__init__()
        self.spectral_length = int(spectral_length)
        c = int(channels)
        self.features = nn.Sequential(
            nn.Conv1d(1, c, kernel_size=9, stride=4, padding=4),
            nn.GroupNorm(4, c),
            nn.GELU(),
            nn.Conv1d(c, c * 2, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(4, c * 2),
            nn.GELU(),
            nn.Conv1d(c * 2, c * 2, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, c * 2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(c * 4, c * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(c * 2, out_dim),
        )

    def forward(self, raw_spectrum: torch.Tensor) -> torch.Tensor:
        if raw_spectrum.ndim != 2:
            raise ValueError("raw_spectrum must have shape [B, L]")
        if raw_spectrum.shape[1] != self.spectral_length:
            raw_spectrum = F.interpolate(
                raw_spectrum.unsqueeze(1), size=self.spectral_length, mode="linear", align_corners=False
            ).squeeze(1)
        h = self.features(raw_spectrum.unsqueeze(1))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled)


class PhysicsMappingExpert(nn.Module):
    def __init__(
        self,
        pca_dim: int,
        phys_dim: int,
        out_dim: int,
        trough_indices: list[int],
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.trough_indices = list(trough_indices)
        in_dim = pca_dim + phys_dim + len(self.trough_indices)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z_pca: torch.Tensor, f_phys: torch.Tensor) -> torch.Tensor:
        troughs = f_phys[:, self.trough_indices]
        return self.mlp(torch.cat([z_pca, f_phys, troughs**2], dim=-1))


class RawSpectrumMambaExpert(nn.Module):
    def __init__(
        self,
        out_dim: int,
        spectral_length: int = 2048,
        d_model: int = 64,
        d_state: int = 64,
        patch_size: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if spectral_length < patch_size or spectral_length % patch_size:
            raise ValueError("spectral_length must be a positive multiple of patch_size")
        from mamba_ssm import Mamba2

        self.spectral_length = int(spectral_length)
        self.patch = nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.norm_in = nn.LayerNorm(d_model)
        self.forward_block = Mamba2(d_model=d_model, d_state=d_state, d_conv=4, expand=2)
        self.backward_block = Mamba2(d_model=d_model, d_state=d_state, d_conv=4, expand=2)
        self.norm_out = nn.LayerNorm(d_model)
        self.out = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, raw_spectrum: torch.Tensor) -> torch.Tensor:
        if raw_spectrum.ndim != 2:
            raise ValueError("raw_spectrum must have shape [B, L]")
        if raw_spectrum.shape[1] != self.spectral_length:
            raw_spectrum = F.interpolate(
                raw_spectrum.unsqueeze(1), size=self.spectral_length, mode="linear", align_corners=False
            ).squeeze(1)
        tokens = self.norm_in(self.patch(raw_spectrum.unsqueeze(1)).transpose(1, 2))
        forward = self.forward_block(tokens)
        backward = torch.flip(self.backward_block(torch.flip(tokens, dims=[1])), dims=[1])
        encoded = self.norm_out(forward + backward)
        pooled = torch.cat([encoded.mean(dim=1), encoded.amax(dim=1)], dim=-1)
        return self.out(pooled)


class HeterogeneousTopKRouter(nn.Module):
    def __init__(
        self, input_dim: int, num_experts: int = 4, top_k: int = 2, temperature: float = 1.0
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.temperature = max(float(temperature), 1e-4)
        self.gate = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, num_experts),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.gate(x)
        weights = torch.softmax(logits / self.temperature, dim=-1)
        top_vals, top_idx = torch.topk(weights, self.top_k, dim=-1)
        sparse = torch.zeros_like(weights).scatter(1, top_idx, top_vals)
        sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return sparse, logits


class ConditionEncoder(nn.Module):
    def __init__(self, in_dim: int, condition_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, condition_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(condition_dim * 2, condition_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class FeatureWiseAffineFiLM(nn.Module):
    def __init__(self, condition_dim: int, hidden_dim: int, scale: float = 0.1) -> None:
        super().__init__()
        self.scale = scale
        self.gamma_proj = nn.Linear(condition_dim, hidden_dim)
        self.beta_proj = nn.Linear(condition_dim, hidden_dim)
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.zeros_(self.gamma_proj.bias)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.zeros_(self.beta_proj.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return h * (1.0 + self.scale * torch.tanh(self.gamma_proj(cond))) + self.scale * self.beta_proj(cond)


class QuadraticPhysicsTemperatureHead(nn.Module):
    def __init__(
        self,
        head_hidden_dim: int,
        n_troughs: int,
        temp_context_dim: int,
        dropout: float = 0.15,
        residual_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.quad_base = nn.Linear(2 * n_troughs, 1)
        residual_in = head_hidden_dim + 2 * n_troughs + temp_context_dim
        self.residual_mlp = nn.Sequential(
            nn.LayerNorm(residual_in),
            nn.Linear(residual_in, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, head_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim // 2, 1),
        )
        init_clamped = max(0.01, min(0.99, residual_scale_init))
        self.residual_logit = nn.Parameter(torch.tensor(math.log(init_clamped / (1.0 - init_clamped))))

    def forward(
        self,
        temp_shared: torch.Tensor,
        troughs: torch.Tensor,
        trough_sq: torch.Tensor,
        temp_ctx: torch.Tensor,
    ) -> torch.Tensor:
        T_base = self.quad_base(torch.cat([troughs, trough_sq], dim=-1))
        T_res = self.residual_mlp(torch.cat([temp_shared, troughs, trough_sq, temp_ctx], dim=-1))
        return T_base + torch.sigmoid(self.residual_logit) * T_res


class LinearPhysicsSalinityHead(nn.Module):
    def __init__(
        self,
        head_hidden_dim: int,
        n_troughs: int,
        dropout: float = 0.15,
        residual_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.linear_base = nn.Linear(n_troughs, 1)
        residual_in = head_hidden_dim + n_troughs
        self.residual_mlp = nn.Sequential(
            nn.LayerNorm(residual_in),
            nn.Linear(residual_in, head_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim // 2, 1),
        )
        init_clamped = max(0.01, min(0.99, residual_scale_init))
        self.residual_logit = nn.Parameter(torch.tensor(math.log(init_clamped / (1.0 - init_clamped))))

    def forward(self, sal_shared: torch.Tensor, troughs: torch.Tensor) -> torch.Tensor:
        S_base = self.linear_base(troughs)
        S_res = self.residual_mlp(torch.cat([sal_shared, troughs], dim=-1))
        return S_base + torch.sigmoid(self.residual_logit) * S_res


class HeterogeneousMoE(nn.Module):
    def __init__(
        self,
        pca_dim: int,
        phys_dim: int,
        trough_indices: list[int],
        expert_out_dim: int = 64,
        hidden_dim: int = 128,
        top_k: int = 2,
        dropout: float = 0.15,
        head_hidden_dim: int = 64,
        temp_context_out_dim: int = 64,
        condition_film_cfg: dict | None = None,
        physics_heads_cfg: dict | None = None,
        hsg_cfg: dict | None = None,
        mamba_cfg: dict | None = None,
    ) -> None:
        super().__init__()
        self.trough_indices = list(trough_indices)
        in_dim = pca_dim + phys_dim
        self.shared_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        mamba_cfg = mamba_cfg or {}
        spectral_length = int(mamba_cfg.get("spectral_length", 2048))
        self.expert_mlp = MLPExpert(hidden_dim, hidden_dim, expert_out_dim, dropout)
        self.expert_cnn = RawSpectrumCNNExpert(
            expert_out_dim,
            spectral_length=spectral_length,
            channels=max(hidden_dim // 4, 16),
            dropout=dropout,
        )
        self.expert_phys = PhysicsMappingExpert(
            pca_dim,
            phys_dim,
            expert_out_dim,
            trough_indices=self.trough_indices,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.expert_mamba = RawSpectrumMambaExpert(
            expert_out_dim,
            spectral_length=spectral_length,
            d_model=int(mamba_cfg.get("d_model", 64)),
            d_state=int(mamba_cfg.get("d_state", 64)),
            patch_size=int(mamba_cfg.get("patch_size", 16)),
            dropout=dropout,
        )

        hsg_cfg = hsg_cfg or {}
        self.router = HeterogeneousTopKRouter(
            hidden_dim,
            num_experts=4,
            top_k=min(top_k, 4),
            temperature=float(hsg_cfg.get("temperature", 1.0)),
        )

        film_cfg = condition_film_cfg or {}
        cond_dim = int(film_cfg.get("condition_dim", 32))
        self.condition_encoder = ConditionEncoder(
            phys_dim, cond_dim, float(film_cfg.get("dropout", 0.1))
        )
        self.film = FeatureWiseAffineFiLM(cond_dim, hidden_dim, float(film_cfg.get("scale", 0.1)))

        self.temp_encoder = SpectralTempEncoder(out_dim=temp_context_out_dim, dropout=dropout)
        self.shared_head = nn.Sequential(
            nn.LayerNorm(expert_out_dim),
            nn.Linear(expert_out_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        phys_head_cfg = physics_heads_cfg or {}
        n_troughs = len(self.trough_indices)
        self.temperature_head = QuadraticPhysicsTemperatureHead(
            head_hidden_dim=head_hidden_dim,
            n_troughs=n_troughs,
            temp_context_dim=temp_context_out_dim,
            dropout=dropout,
            residual_scale_init=float(phys_head_cfg.get("temperature_residual_scale_init", 0.1)),
        )
        self.salinity_head = LinearPhysicsSalinityHead(
            head_hidden_dim=head_hidden_dim,
            n_troughs=n_troughs,
            dropout=dropout,
            residual_scale_init=float(phys_head_cfg.get("salinity_residual_scale_init", 0.1)),
        )

    def forward(
        self, z_pca: torch.Tensor, f_phys: torch.Tensor, raw_spectrum: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        h_shared = self.shared_proj(torch.cat([z_pca, f_phys], dim=-1))
        h_shared = self.film(h_shared, self.condition_encoder(f_phys))

        route_weights, route_logits = self.router(h_shared)
        expert_outputs = [
            self.expert_mlp(h_shared),
            self.expert_cnn(raw_spectrum),
            self.expert_phys(z_pca, f_phys),
            self.expert_mamba(raw_spectrum),
        ]
        mixed = torch.sum(torch.stack(expert_outputs, dim=1) * route_weights.unsqueeze(-1), dim=1)

        troughs = f_phys[:, self.trough_indices]
        trough_sq = troughs**2
        temp_ctx = self.temp_encoder(raw_spectrum)
        temp_shared = self.shared_head(mixed.detach())
        sal_shared = self.shared_head(mixed)

        temperature = self.temperature_head(temp_shared, troughs, trough_sq, temp_ctx)
        salinity = self.salinity_head(sal_shared, troughs)
        return {
            "prediction": torch.cat([temperature, salinity], dim=-1),
            "route_weights": route_weights,
            "route_logits": route_logits,
        }


class AdapterLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        bottleneck_dim: int = 8,
        dropout: float = 0.15,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bottleneck_dim = bottleneck_dim
        self.scale = scale
        device = linear.weight.device
        dtype = linear.weight.dtype

        self.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)

        self.adapter_down = nn.Linear(self.out_features, bottleneck_dim, device=device, dtype=dtype)
        self.adapter_up = nn.Linear(bottleneck_dim, self.out_features, device=device, dtype=dtype)
        self.adapter_act = nn.GELU()
        self.adapter_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.adapter_up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.weight, self.bias)
        a = self.adapter_up(self.adapter_dropout(self.adapter_act(self.adapter_down(h))))
        return h + self.scale * a


def apply_adapter_to_model(
    model: nn.Module,
    bottleneck_dim: int = 8,
    dropout: float = 0.15,
    scale: float = 1.0,
    exclude_modules: list[str] | None = None,
) -> nn.Module:
    exclude_modules = exclude_modules or []
    module_dict = dict(model.named_modules())
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if any(s in name for s in exclude_modules):
            continue
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = module_dict[parent_name]
        else:
            parent, child_name = model, name
        setattr(
            parent,
            child_name,
            AdapterLinear(module, bottleneck_dim=bottleneck_dim, dropout=dropout, scale=scale),
        )
    return model


def freeze_non_adapter(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_("adapter_down" in name or "adapter_up" in name)


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adapter = sum(
        p.numel()
        for name, p in model.named_parameters()
        if "adapter_down" in name or "adapter_up" in name
    )
    return {"total": total, "trainable": trainable, "frozen": total - trainable, "adapter": adapter}
