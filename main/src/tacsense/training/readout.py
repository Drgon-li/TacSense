"""Complete TacSense V4 Level A-D supervised head.

V3/V3.5 registries are intentionally not imported.  The head exposes every
V4 Level A-D task even when a task is validation-gated or conditional; sample
masks, not module deletion, control whether a target contributes to loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from torch import Tensor, nn

from .registry import (
    V4_ACTIVE_TRAINING_LABELS_V2_1,
    V4_ACTIVE_TRAINING_LABELS_V2_2,
    V4_REGISTRY_ID_V2_1,
    V4_REGISTRY_ID_V2_2,
    get_complete_registry_specs,
)


V4_FORMAL_LABELS_V2_1: tuple[str, ...] = tuple(
    spec.name for spec in get_complete_registry_specs(V4_REGISTRY_ID_V2_1)
)
V4_FORMAL_LABELS_V2_2: tuple[str, ...] = tuple(
    spec.name for spec in get_complete_registry_specs(V4_REGISTRY_ID_V2_2)
)
V4_FORMAL_LABEL_SET_V2_1 = frozenset(V4_FORMAL_LABELS_V2_1)
V4_FORMAL_LABEL_SET_V2_2 = frozenset(V4_FORMAL_LABELS_V2_2)

# Backward-compatible unversioned exports stay pinned to historical v2.1.
V4_FORMAL_LABELS: tuple[str, ...] = V4_FORMAL_LABELS_V2_1
V4_FORMAL_LABEL_SET = V4_FORMAL_LABEL_SET_V2_1

# This is an admission overlay, not a replacement registry or a new label
# family.  It is retained for reports that compare current admitted evidence.
V4_CLOSURE_ADMITTED_LABELS: tuple[str, ...] = (
    "contact_state",
    "sensor_total_normal_force_n",
    "sensor_total_normal_force_rate_n_s",
    "cop_xy_m",
    "cop_velocity_xy_m_s",
    "active_taxel_count",
    "hard_support_area_m2",
    "soft_effective_support_area_m2",
    "patch_radius_m",
    "patch_eccentricity",
    "patch_orientation_sin2theta",
    "patch_orientation_cos2theta",
    "tactile_delta_energy_n2",
    "temporal_force_variance_n2",
    "contact_onset_flag",
    "contact_release_flag",
    "contact_loss_flag",
    "recontact_flag",
    "recovery_flag",
    "future_contact_loss_risk_h5",
    "future_contact_loss_risk_h10",
    "future_contact_loss_risk_h25",
    "time_to_contact_loss_s",
)

# Heads remain complete (61); the default loss uses the 58 active labels.
V4_DEFAULT_PILOT_ENABLED_LABELS: tuple[str, ...] = V4_ACTIVE_TRAINING_LABELS_V2_1
V4_DEFAULT_PILOT_ENABLED_LABELS_V2_2: tuple[str, ...] = V4_ACTIVE_TRAINING_LABELS_V2_2

V4_FORBIDDEN_LEGACY_HEAD_NAMES: frozenset[str] = frozenset(
    {
        "normal_force",
        "normal_force_rate",
        "cop_xy",
        "hard_support_area",
        "soft_effective_support_area",
        "tactile_delta_energy",
        "spatial_force_variance",
        "future_contact_loss_risk",
        "patch_geometry",
        "patch_motion_state",
        "transition_offset",
        "contact_wrench",
        "object_twist",
        "qpos",
        "qvel",
    }
)


@dataclass(frozen=True)
class V4FormalTaskSpec:
    name: str
    kind: str
    dim: int
    group: str
    level: str
    state: str
    categories: tuple[str, ...] = ()


def _formal_specs(registry_id: str) -> Mapping[str, V4FormalTaskSpec]:
    return {
        source.name: V4FormalTaskSpec(
            name=source.name,
            kind=source.kind,
            dim=source.dim,
            group=source.group,
            level=source.level,
            state=source.state,
            categories=source.categories,
        )
        for source in get_complete_registry_specs(registry_id)
    }


V4_FORMAL_SPECS_V2_1: Mapping[str, V4FormalTaskSpec] = _formal_specs(V4_REGISTRY_ID_V2_1)
V4_FORMAL_SPECS_V2_2: Mapping[str, V4FormalTaskSpec] = _formal_specs(V4_REGISTRY_ID_V2_2)
V4_FORMAL_SPECS_BY_REGISTRY: Mapping[str, Mapping[str, V4FormalTaskSpec]] = {
    V4_REGISTRY_ID_V2_1: V4_FORMAL_SPECS_V2_1,
    V4_REGISTRY_ID_V2_2: V4_FORMAL_SPECS_V2_2,
}


def get_formal_specs(registry_id: str = V4_REGISTRY_ID_V2_1) -> Mapping[str, V4FormalTaskSpec]:
    try:
        return V4_FORMAL_SPECS_BY_REGISTRY[str(registry_id)]
    except KeyError as error:
        raise ValueError(
            f"unknown V4 formal registry {registry_id!r}; "
            f"allowed={sorted(V4_FORMAL_SPECS_BY_REGISTRY)}"
        ) from error


def _spec(name: str, registry_id: str = V4_REGISTRY_ID_V2_1) -> V4FormalTaskSpec:
    try:
        return get_formal_specs(registry_id)[name]
    except KeyError as error:
        raise KeyError(f"{name!r} is not present in registry {registry_id}") from error


# Historical compatibility views.
V4_FORMAL_SPECS: Mapping[str, V4FormalTaskSpec] = V4_FORMAL_SPECS_V2_1
V4_VECTOR_REGRESSION_LABELS: Mapping[str, int] = {
    name: spec.dim for name, spec in V4_FORMAL_SPECS.items() if spec.kind == "vector"
}
V4_SCALAR_REGRESSION_LABELS = frozenset(
    name for name, spec in V4_FORMAL_SPECS.items()
    if spec.kind not in {"binary", "categorical", "multilabel", "vector"}
)
V4_BINARY_LABELS = frozenset(
    name for name, spec in V4_FORMAL_SPECS.items() if spec.kind == "binary"
)
V4_CATEGORICAL_LABELS = frozenset(
    name for name, spec in V4_FORMAL_SPECS.items() if spec.kind == "categorical"
)
V4_MULTILABEL_LABELS = frozenset(
    name for name, spec in V4_FORMAL_SPECS.items() if spec.kind == "multilabel"
)
V4_RARE_EVENT_LABELS = frozenset(
    name for name, spec in V4_FORMAL_SPECS.items() if spec.level == "D"
)
V4_TASK_GROUPS: Mapping[str, str] = {
    name: spec.group for name, spec in V4_FORMAL_SPECS.items()
}


def registry_labels(registry_id: str = V4_REGISTRY_ID_V2_1) -> tuple[str, ...]:
    return tuple(get_formal_specs(registry_id))


def registry_active_training_labels(
    registry_id: str = V4_REGISTRY_ID_V2_1,
) -> tuple[str, ...]:
    if registry_id == V4_REGISTRY_ID_V2_1:
        return V4_ACTIVE_TRAINING_LABELS_V2_1
    if registry_id == V4_REGISTRY_ID_V2_2:
        return V4_ACTIVE_TRAINING_LABELS_V2_2
    get_formal_specs(registry_id)  # produce the canonical validation error
    raise AssertionError("unreachable")


def registry_binary_labels(registry_id: str = V4_REGISTRY_ID_V2_1) -> frozenset[str]:
    return frozenset(
        name for name, spec in get_formal_specs(registry_id).items() if spec.kind == "binary"
    )


def registry_task_groups(registry_id: str = V4_REGISTRY_ID_V2_1) -> Mapping[str, str]:
    return {name: spec.group for name, spec in get_formal_specs(registry_id).items()}


def registry_rare_event_labels(registry_id: str = V4_REGISTRY_ID_V2_1) -> frozenset[str]:
    return frozenset(
        name for name, spec in get_formal_specs(registry_id).items() if spec.level == "D"
    )


def validate_enabled_tasks(
    enabled: Sequence[str],
    registry_id: str = V4_REGISTRY_ID_V2_1,
) -> tuple[str, ...]:
    values = tuple(dict.fromkeys(str(name) for name in enabled))
    known = frozenset(get_formal_specs(registry_id))
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"unknown V4 formal tasks for {registry_id}: {unknown}")
    return values


class V4FormalMultiTaskHead(nn.Module):
    """Shared z_global[128] readout for one explicit Level A-D registry."""

    def __init__(
        self,
        *,
        global_dim: int = 128,
        dropout: float = 0.0,
        registry_id: str = V4_REGISTRY_ID_V2_1,
    ) -> None:
        super().__init__()
        if int(global_dim) != 128:
            raise ValueError(f"V4 formal head requires global_dim=128, got {global_dim}")
        self.global_dim = 128
        self.dropout = float(dropout)
        self.registry_id = str(registry_id)
        self.specs = dict(get_formal_specs(self.registry_id))
        if len(self.specs) != 61:
            raise AssertionError("V4 complete Level A-D registry must contain exactly 61 names")
        forbidden = set(self.specs).intersection(V4_FORBIDDEN_LEGACY_HEAD_NAMES)
        if forbidden:
            raise AssertionError(f"legacy head names forbidden in V4 formal path: {sorted(forbidden)}")
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(self.global_dim),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.global_dim, spec.dim),
                )
                for name, spec in self.specs.items()
            }
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        incompatible_name = (
            "load_transfer_observable_flag"
            if self.registry_id == V4_REGISTRY_ID_V2_2
            else "stable_load_transfer_flag"
        )
        incompatible_prefix = f"{prefix}heads.{incompatible_name}."
        if any(key.startswith(incompatible_prefix) for key in state_dict):
            raise RuntimeError(
                "checkpoint formal head registry is semantically incompatible with "
                f"{self.registry_id}; load-transfer heads must not be aliased or reused"
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, z_global: Tensor) -> dict[str, Tensor]:
        if z_global.ndim != 2 or z_global.shape[-1] != self.global_dim:
            raise ValueError(
                f"V4 formal heads require z_global [B,{self.global_dim}], got {tuple(z_global.shape)}"
            )
        return {name: head(z_global).float() for name, head in self.heads.items()}

    @property
    def output_dimensions(self) -> dict[str, int]:
        return {name: spec.dim for name, spec in self.specs.items()}

    @property
    def binary_labels(self) -> frozenset[str]:
        return registry_binary_labels(self.registry_id)

    @property
    def rare_event_labels(self) -> frozenset[str]:
        return registry_rare_event_labels(self.registry_id)

    @property
    def default_pilot_enabled_labels(self) -> tuple[str, ...]:
        return registry_active_training_labels(self.registry_id)
