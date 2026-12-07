"""TacSense V4.1 Level-E decoders with a strict z_global-only boundary."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


V41_LEVEL_E_DECODER_API = "tacsense_v4_1_zglobal_decoder_v6"
V41_DECODER_PROFILES = ("small", "large")


@dataclass(frozen=True)
class V41DecoderProfile:
    name: str
    hidden_dim: int
    future_rank: int
    expected_parameters: int


V41_DECODER_PROFILE_SPECS: Mapping[str, V41DecoderProfile] = {
    "small": V41DecoderProfile("small", 64, 16, 203_972),
    "large": V41DecoderProfile("large", 256, 32, 919_636),
}


class _V41FutureDeltaHead(nn.Module):
    """One continuous low-rank head for all ten adjacent future deltas."""

    def __init__(
        self,
        hidden_dim: int,
        rank: int,
        *,
        horizons: int,
        num_taxels: int,
        zero_output: bool = False,
    ) -> None:
        super().__init__()
        self.horizons = int(horizons)
        self.rank = int(rank)
        self.num_taxels = int(num_taxels)
        self.horizon_projection = nn.Linear(int(hidden_dim), self.horizons * self.rank)
        self.taxel_projection = nn.Linear(self.rank, self.num_taxels)
        if zero_output:
            # The frozen prior is the exact initial prediction.  Zeroing the
            # first projection makes the representation-conditioned residual
            # identically zero for every z_global without adding parameters.
            nn.init.zeros_(self.horizon_projection.weight)
            nn.init.zeros_(self.horizon_projection.bias)
            nn.init.zeros_(self.taxel_projection.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        latent = self.horizon_projection(hidden).view(-1, self.horizons, self.rank)
        return self.taxel_projection(latent)


class _V41OrdinalMagnitudeHead(nn.Module):
    """Prior-residual CORAL logits with structural monotonicity.

    The frozen horizon x taxel prior supplies five ordered cumulative logits.
    ``z_global`` predicts a shared ordinal-location correction, while the
    existing 10 + 40 global parameters shift the origin and rescale the four
    strictly positive prior gaps.  Zero corrections reproduce the frozen
    prior exactly; positive gap scaling guarantees ordered logits for every
    forward pass.
    """

    def __init__(
        self, hidden_dim: int, rank: int, *, horizons: int, num_taxels: int,
        num_bins: int = 6,
    ) -> None:
        super().__init__()
        if int(num_bins) != 6:
            raise ValueError("V4.1 Objective-v4 requires exactly six magnitude bins")
        self.horizons = int(horizons)
        self.num_bins = int(num_bins)
        self.score = _V41FutureDeltaHead(
            hidden_dim,
            rank,
            horizons=horizons,
            num_taxels=num_taxels,
            zero_output=True,
        )
        self.threshold_origin = nn.Parameter(torch.zeros(self.horizons, 1))
        self.threshold_increment_raw = nn.Parameter(
            torch.zeros(self.horizons, self.num_bins - 2)
        )

    def forward(self, hidden: Tensor, prior_logits: Tensor) -> Tensor:
        if prior_logits.shape != (self.horizons, self.score.num_taxels, self.num_bins - 1):
            raise ValueError("V4.1 E3 ordinal prior logits must be [10,96,5]")
        prior_logits = prior_logits.to(hidden)
        prior_gaps = prior_logits[..., :-1] - prior_logits[..., 1:]
        if not bool((prior_gaps > 0).all()):
            raise ValueError("V4.1 E3 ordinal prior logits must be strictly ordered")
        gap_delta = prior_gaps * (
            torch.exp(self.threshold_increment_raw.to(hidden).unsqueeze(1)) - 1.0
        )
        origin = self.threshold_origin.to(hidden).unsqueeze(1).expand(
            self.horizons, self.score.num_taxels, 1
        )
        offset = torch.cat(
            (
                origin,
                origin - gap_delta.cumsum(dim=-1),
            ),
            dim=-1,
        )
        return prior_logits + self.score(hidden).unsqueeze(-1) + offset


def _bounded_positive_weight(prevalence: float) -> float:
    value = float(prevalence)
    if not 0.0 < value < 1.0:
        raise ValueError(f"change prevalence must lie in (0,1), got {value}")
    return min(8.0, math.sqrt((1.0 - value) / value))


class _V41ChangePresenceHead(nn.Module):
    """Low-rank per-element change logits with a frozen train-only prior."""

    def __init__(
        self,
        hidden_dim: int,
        rank: int,
        *,
        steps: int,
        num_taxels: int,
        prevalence: tuple[float, ...],
    ) -> None:
        super().__init__()
        if len(prevalence) != int(steps):
            raise ValueError("change prevalence must provide one value per trajectory step")
        self.steps = int(steps)
        self.rank = int(rank)
        self.num_taxels = int(num_taxels)
        self.step_projection = nn.Linear(int(hidden_dim), self.steps * self.rank)
        self.taxel_projection = nn.Linear(self.rank, self.num_taxels)
        # BCE positive weighting shifts the optimal logit by log(w+).  Store the
        # corresponding weighted-logit prior so corrected probabilities start
        # near the frozen public-train prevalence without exposing targets.
        prior = [
            math.log(value / (1.0 - value)) + math.log(_bounded_positive_weight(value))
            for value in prevalence
        ]
        self.register_buffer(
            "weighted_logit_prior",
            torch.tensor(prior, dtype=torch.float32).view(1, self.steps, 1),
            persistent=True,
        )

    def forward(self, hidden: Tensor) -> Tensor:
        latent = self.step_projection(hidden).view(-1, self.steps, self.rank)
        residual = self.taxel_projection(latent)
        return residual + self.weighted_logit_prior.to(residual)


class _V41HistoricalFrameQueryHead(nn.Module):
    """Training-only z-conditioned temporal x taxel query decoder.

    Temporal/taxel embeddings contain position only.  Tactile content enters
    exclusively through the projected ``z_global``; targets, masks, raw
    tactile history, event labels, and Sampling-v2 strata are not arguments.
    """

    def __init__(
        self,
        hidden_dim: int,
        query_dim: int,
        *,
        frames: int,
        num_taxels: int,
        support_prevalence: float,
    ) -> None:
        super().__init__()
        if not 0.0 < float(support_prevalence) < 1.0:
            raise ValueError("E2 support prevalence must lie in (0,1)")
        self.frames = int(frames)
        self.num_taxels = int(num_taxels)
        self.query_dim = int(query_dim)
        self.z_projection = nn.Linear(int(hidden_dim), self.query_dim)
        self.temporal_position = nn.Parameter(
            torch.empty(self.frames, self.query_dim)
        )
        self.taxel_position = nn.Parameter(
            torch.empty(self.num_taxels, self.query_dim)
        )
        self.query_norm = nn.LayerNorm(self.query_dim)
        self.query_mixing = nn.Linear(self.query_dim, self.query_dim)
        self.support_output = nn.Linear(self.query_dim, 1)
        self.amplitude_output = nn.Linear(self.query_dim, 1)
        weighted_prior = (
            math.log(float(support_prevalence) / (1.0 - float(support_prevalence)))
            + math.log(_bounded_positive_weight(float(support_prevalence)))
        )
        self.register_buffer(
            "support_weighted_logit_prior",
            torch.tensor(weighted_prior, dtype=torch.float32),
            persistent=True,
        )
        nn.init.normal_(self.temporal_position, std=0.02)
        nn.init.normal_(self.taxel_position, std=0.02)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        query = (
            self.z_projection(hidden)[:, None, None, :]
            + self.temporal_position.to(hidden)[None, :, None, :]
            + self.taxel_position.to(hidden)[None, None, :, :]
        )
        query = torch.nn.functional.gelu(
            self.query_mixing(self.query_norm(query))
        )
        support = self.support_output(query).squeeze(-1)
        support = support + self.support_weighted_logit_prior.to(support)
        amplitude = self.amplitude_output(query).squeeze(-1)
        return support, amplitude


class V41LevelEDecoder(nn.Module):
    """Decode E1/E2/E3 strictly from one or more ``z_global[128]`` views.

    The public forward interface deliberately has no tactile, validity-mask,
    branch-token, or encoder-internal argument.  A caller may provide any
    subset of the three views; only the corresponding predictions are emitted.
    """

    def __init__(
        self,
        *,
        profile: str = "small",
        global_dim: int = 128,
        input_frames: int = 25,
        num_taxels: int = 96,
        future_horizons: int = 10,
        e2_support_prevalence: float = 0.08,
        e3_change_prevalence: tuple[float, ...] | None = None,
        e3_sign_prior_horizon_taxel: tuple[tuple[float, ...], ...] | None = None,
        e3_magnitude_prior_horizon_taxel_bin: tuple[
            tuple[tuple[float, ...], ...], ...
        ] | None = None,
    ) -> None:
        super().__init__()
        if int(global_dim) != 128:
            raise ValueError("V4.1 Level-E decoder requires global_dim=128")
        if int(input_frames) != 25 or int(num_taxels) != 96:
            raise ValueError("V4.1 Level-E decoder requires input shape [25,96]")
        if int(future_horizons) != 10:
            raise ValueError("V4.1 E3 requires exactly ten adjacent future horizons")
        try:
            spec = V41_DECODER_PROFILE_SPECS[str(profile)]
        except KeyError as error:
            raise ValueError(
                f"unknown V4.1 decoder profile {profile!r}; allowed={V41_DECODER_PROFILES}"
            ) from error

        self.api_version = V41_LEVEL_E_DECODER_API
        self.profile = spec.name
        self.global_dim = 128
        self.hidden_dim = spec.hidden_dim
        self.future_rank = spec.future_rank
        self.input_frames = 25
        self.num_taxels = 96
        self.future_horizons = 10
        if e3_change_prevalence is None:
            e3_change_prevalence = (0.02,) * self.future_horizons
        self.e2_support_prevalence = float(e2_support_prevalence)
        self.e3_change_prevalence = tuple(float(value) for value in e3_change_prevalence)
        sign_prior = torch.as_tensor(
            e3_sign_prior_horizon_taxel
            if e3_sign_prior_horizon_taxel is not None
            else [[0.5] * self.num_taxels for _ in range(self.future_horizons)],
            dtype=torch.float32,
        )
        magnitude_prior = torch.as_tensor(
            e3_magnitude_prior_horizon_taxel_bin
            if e3_magnitude_prior_horizon_taxel_bin is not None
            else [
                [[1.0 / 6.0] * 6 for _ in range(self.num_taxels)]
                for _ in range(self.future_horizons)
            ],
            dtype=torch.float32,
        )
        if sign_prior.shape != (10, 96) or not bool(
            torch.isfinite(sign_prior).all()
            and (sign_prior > 0).all()
            and (sign_prior < 1).all()
        ):
            raise ValueError("V4.1 E3 sign prior must be finite probabilities [10,96]")
        if magnitude_prior.shape != (10, 96, 6) or not bool(
            torch.isfinite(magnitude_prior).all()
            and (magnitude_prior > 0).all()
            and torch.allclose(magnitude_prior.sum(dim=-1), torch.ones(10, 96), atol=1.0e-5)
        ):
            raise ValueError("V4.1 E3 magnitude prior must be positive normalized [10,96,6]")
        magnitude_cumulative = 1.0 - magnitude_prior.cumsum(dim=-1)[..., :-1]
        self.register_buffer(
            "e3_sign_prior_logits",
            torch.logit(sign_prior.clamp(1.0e-6, 1.0 - 1.0e-6)),
            persistent=True,
        )
        self.register_buffer(
            "e3_magnitude_prior_cumulative_logits",
            torch.logit(magnitude_cumulative.clamp(1.0e-6, 1.0 - 1.0e-6)),
            persistent=True,
        )
        self.trunk = nn.Sequential(
            nn.LayerNorm(self.global_dim),
            nn.Linear(self.global_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.e1_spatial_infill = nn.Linear(
            self.hidden_dim, self.input_frames * self.num_taxels
        )
        # E2-v8 factorizes historical frame recovery into active support and
        # GT-active conditional amplitude.  Position queries carry no tactile
        # content; both predictions remain strict functions of z_global.
        self.e2_frame_query = _V41HistoricalFrameQueryHead(
            self.hidden_dim,
            self.future_rank,
            frames=self.input_frames,
            num_taxels=self.num_taxels,
            support_prevalence=self.e2_support_prevalence,
        )
        self.e3_sign = _V41FutureDeltaHead(
            self.hidden_dim,
            self.future_rank,
            horizons=self.future_horizons,
            num_taxels=self.num_taxels,
            zero_output=True,
        )
        self.e3_magnitude_ordinal = _V41OrdinalMagnitudeHead(
            self.hidden_dim,
            self.future_rank,
            horizons=self.future_horizons,
            num_taxels=self.num_taxels,
            num_bins=6,
        )
        self.e3_change_presence = _V41ChangePresenceHead(
            self.hidden_dim,
            self.future_rank,
            steps=self.future_horizons,
            num_taxels=self.num_taxels,
            prevalence=self.e3_change_prevalence,
        )
        actual = sum(parameter.numel() for parameter in self.parameters())
        if actual != spec.expected_parameters:
            raise AssertionError(
                f"V4.1 {self.profile} decoder parameter drift: "
                f"expected={spec.expected_parameters}, actual={actual}"
            )

    @staticmethod
    def _require_z(name: str, value: Tensor | None) -> Tensor | None:
        if value is None:
            return None
        if value.ndim != 2 or value.shape[-1] != 128:
            raise ValueError(f"{name} must be z_global [B,128], got {tuple(value.shape)}")
        return value

    def forward(
        self,
        *,
        z_e1: Tensor | None = None,
        z_e2: Tensor | None = None,
        z_e3: Tensor | None = None,
    ) -> dict[str, Tensor]:
        values = {
            "z_e1": self._require_z("z_e1", z_e1),
            "z_e2": self._require_z("z_e2", z_e2),
            "z_e3": self._require_z("z_e3", z_e3),
        }
        if all(value is None for value in values.values()):
            raise ValueError("V4.1 Level-E decoder requires at least one z_global view")
        output: dict[str, Tensor] = {}
        if values["z_e1"] is not None:
            hidden = self.trunk(values["z_e1"])
            output["e1_spatial_infill"] = self.e1_spatial_infill(hidden).view(
                -1, self.input_frames, self.num_taxels
            )
        if values["z_e2"] is not None:
            hidden = self.trunk(values["z_e2"])
            support, amplitude = self.e2_frame_query(hidden)
            output["e2_support_logits"] = support
            output["e2_conditional_amplitude"] = amplitude
        if values["z_e3"] is not None:
            hidden = self.trunk(values["z_e3"])
            output["e3_change_logits"] = self.e3_change_presence(hidden)
            output["e3_sign_logits"] = (
                self.e3_sign(hidden) + self.e3_sign_prior_logits.to(hidden).unsqueeze(0)
            )
            output["e3_magnitude_ordinal_logits"] = self.e3_magnitude_ordinal(
                hidden, self.e3_magnitude_prior_cumulative_logits
            )
        return output


__all__ = [
    "V41_DECODER_PROFILES",
    "V41_DECODER_PROFILE_SPECS",
    "V41_LEVEL_E_DECODER_API",
    "V41DecoderProfile",
    "V41LevelEDecoder",
]
