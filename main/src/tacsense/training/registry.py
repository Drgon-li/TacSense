"""Canonical TacSense V4 Level A-D supervision authority.

This module deliberately contains no V3 aliases and no simulator-only target.
The collection YAML is the serialized contract; these immutable specs are the
model/loss-facing projection of the same contract.  Admission status is kept
separate from head presence: a conditional task still has a head and builder,
but its per-sample mask remains false until evidence is validated.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping


@dataclass(frozen=True)
class CompleteV4LabelSpec:
    name: str
    level: str
    kind: str
    dim: int
    group: str
    state: str
    unit: str
    categories: tuple[str, ...] = ()


def _s(
    name: str,
    level: str,
    kind: str,
    dim: int,
    group: str,
    state: str = "validation_gated_candidate",
    unit: str = "unitless",
    categories: tuple[str, ...] = (),
) -> CompleteV4LabelSpec:
    return CompleteV4LabelSpec(name, level, kind, dim, group, state, unit, categories)


# Explicit registry identifiers.  V2.1 remains the default for historical
# releases; callers must opt in to V2.2.  In particular, V2.2 is not an alias
# for V2.1 because its load-transfer target has different semantics.
V4_REGISTRY_ID_V2_1 = "complete_v4_level_a_d_v2_1"
V4_REGISTRY_ID_V2_2 = "complete_v4_level_a_d_v2_2"
V4_REGISTRY_VERSION_V2_1 = "tacsense_v4_complete_level_a_d_v2.1"
V4_REGISTRY_VERSION_V2_2 = "tacsense_v4_complete_level_a_d_v2.2"


# This is intentionally ordered by V4 level and then by causal use.  Do not
# replace it with the historical V3 task registry or the 23-item admission
# subset.
V4_LEVEL_A_D_SPECS_V2_1: tuple[CompleteV4LabelSpec, ...] = (
    # Level A: sensor-intrinsic state and map-derived quantities.
    _s("contact_state", "A", "binary", 1, "contact_state", "core_formal_candidate", "flag"),
    _s("sensor_total_normal_force_n", "A", "regression", 1, "force", "core_formal_candidate", "N"),
    _s("sensor_total_normal_force_rate_n_s", "A", "regression", 1, "force", "core_formal_candidate", "N/s"),
    _s("peak_taxel_force_n", "A", "regression", 1, "force", unit="N"),
    _s("cop_xy_m", "A", "vector", 2, "spatial_location", "core_formal_candidate", "m"),
    _s("cop_velocity_xy_m_s", "A", "vector", 2, "spatial_location", "core_formal_candidate", "m/s"),
    _s("cop_acceleration_xy_m_s2", "A", "vector", 2, "spatial_location", unit="m/s^2"),
    _s("active_taxel_count", "A", "regression", 1, "support", "core_formal_candidate", "count"),
    _s("active_sphere_count", "A", "regression", 1, "support", unit="count"),
    _s("hard_support_area_m2", "A", "regression", 1, "support", "core_formal_candidate", "m^2"),
    _s("soft_effective_support_area_m2", "A", "regression", 1, "support", "core_formal_candidate", "m^2"),
    _s("patch_radius_m", "A", "regression", 1, "patch_geometry", "core_formal_candidate", "m"),
    _s("patch_eccentricity", "A", "regression", 1, "patch_geometry", "core_formal_candidate", "ratio"),
    _s("patch_orientation_sin2theta", "A", "regression", 1, "patch_geometry", "core_formal_candidate"),
    _s("patch_orientation_cos2theta", "A", "regression", 1, "patch_geometry", "core_formal_candidate"),
    _s("support_extent_x_m", "A", "regression", 1, "support", unit="m"),
    _s("support_extent_y_m", "A", "regression", 1, "support", unit="m"),
    _s("force_map_entropy", "A", "regression", 1, "patch_geometry", unit="nats"),
    _s("tactile_delta_energy_n2", "A", "regression", 1, "temporal_statistics", "core_formal_candidate", "N^2"),
    _s("temporal_force_variance_n2", "A", "regression", 1, "temporal_statistics", "core_formal_candidate", "N^2"),

    # Level B: contact and loading lifecycle.
    _s(
        "force_phase", "B", "categorical", 3, "contact_temporal", categories=("loading", "holding", "unloading"),
    ),
    _s("contact_onset_flag", "B", "binary", 1, "contact_event", "validation_gated_candidate", "flag"),
    _s("contact_release_flag", "B", "binary", 1, "contact_event", "validation_gated_candidate", "flag"),
    _s("contact_loss_flag", "B", "binary", 1, "contact_event", "validation_gated_candidate", "flag"),
    _s("recontact_flag", "B", "binary", 1, "contact_event", "validation_gated_candidate", "flag"),
    _s("recovery_flag", "B", "binary", 1, "contact_event", "validation_gated_candidate", "flag"),

    # Level C: dynamics derived from the 96-taxel signal.
    _s(
        "motion_state", "C", "categorical", 4, "motion_state", categories=("static", "translation", "rotation", "translation_rotation"),
    ),
    _s("patch_translation_xy_m", "C", "vector", 2, "patch_dynamics", unit="m"),
    _s("orientation_rate_rad_s", "C", "regression", 1, "patch_dynamics", unit="rad/s"),
    _s("area_rate_m2_s", "C", "vector", 2, "patch_dynamics", unit="m^2/s"),
    _s(
        "shape_change", "C", "multilabel", 4, "patch_dynamics", categories=("expansion", "contraction", "elongation", "reorientation"),
    ),

    # Level D: advanced events.  Conditional items remain mask-false until
    # Sensor Observability and domain evidence admit them.
    _s("impact_flag", "D", "binary", 1, "advanced_event", "conditional", "flag"),
    _s("slip_onset_flag", "D", "binary", 1, "slip", "validation_gated_candidate", "flag"),
    _s("slip_stop_flag", "D", "binary", 1, "slip", "validation_gated_candidate", "flag"),
    _s("incipient_slip_flag", "D", "binary", 1, "slip", "conditional", "flag"),
    _s("rotational_slip_flag", "D", "binary", 1, "slip", "conditional", "flag"),
    _s("rolling_flag", "D", "binary", 1, "rolling", "conditional", "flag"),
    _s("rolling_to_slide_flag", "D", "binary", 1, "rolling", "conditional", "flag"),
    _s("multi_patch_flag", "D", "binary", 1, "topology", "conditional", "flag"),
    _s("patch_split_flag", "D", "binary", 1, "topology", "conditional", "flag"),
    _s("patch_merge_flag", "D", "binary", 1, "topology", "conditional", "flag"),
    _s("patch_count", "D", "regression", 1, "topology", "conditional", "count"),
    _s("stability_flag", "D", "binary", 1, "stability", "conditional", "flag"),
    _s("friction_regime", "D", "categorical", 3, "slip", "conditional", categories=("stick", "near_limit", "full_slip")),
    _s("friction_usage", "D", "regression", 1, "slip", "conditional", unit="ratio"),
    _s("slip_velocity_xy_m_s", "D", "vector", 2, "slip", "conditional", "m/s"),
    _s("slip_displacement_xy_m", "D", "vector", 2, "slip", "conditional", "m"),
    _s("rotational_slip_rate_rad_s", "D", "regression", 1, "slip", "conditional", "rad/s"),
    _s("rotational_slip_angle_rad", "D", "regression", 1, "slip", "conditional", "rad"),
    _s("future_slip_risk_h5", "D", "binary", 1, "future_risk", "conditional", "flag"),
    _s("future_slip_risk_h10", "D", "binary", 1, "future_risk", "conditional", "flag"),
    _s("future_slip_risk_h25", "D", "binary", 1, "future_risk", "conditional", "flag"),
    _s("time_to_slip_s", "D", "regression", 1, "future_risk", "conditional", "s"),
    _s("future_contact_loss_risk_h5", "D", "binary", 1, "future_risk", "core_formal_candidate", "flag"),
    _s("future_contact_loss_risk_h10", "D", "binary", 1, "future_risk", "core_formal_candidate", "flag"),
    _s("future_contact_loss_risk_h25", "D", "binary", 1, "future_risk", "core_formal_candidate", "flag"),
    _s("time_to_contact_loss_s", "D", "regression", 1, "future_risk", "core_formal_candidate", "s"),
    _s("time_to_recontact_s", "D", "regression", 1, "future_risk", "validation_gated_candidate", "s"),
    _s("time_to_recovery_s", "D", "regression", 1, "future_risk", "validation_gated_candidate", "s"),
    _s(
        "time_to_event_s", "D", "vector", 4, "future_risk", "conditional", "s",
        categories=("slip", "contact_loss", "recontact", "recovery"),
    ),
    _s("load_transfer_observable_flag", "D", "binary", 1, "load_transfer", "conditional", "flag"),
)

# V2.2 performs one explicit semantic migration.  Only the final registry item
# is replaced so the registry remains 61 heads and every unrelated task keeps
# its exact order and contract.
V4_LEVEL_A_D_SPECS_V2_2: tuple[CompleteV4LabelSpec, ...] = tuple(
    replace(spec, name="stable_load_transfer_flag")
    if spec.name == "load_transfer_observable_flag"
    else spec
    for spec in V4_LEVEL_A_D_SPECS_V2_1
)

V4_LEVEL_A_D_LABELS_V2_1: tuple[str, ...] = tuple(
    spec.name for spec in V4_LEVEL_A_D_SPECS_V2_1
)
V4_LEVEL_A_D_LABELS_V2_2: tuple[str, ...] = tuple(
    spec.name for spec in V4_LEVEL_A_D_SPECS_V2_2
)

# Historical compatibility exports deliberately remain pinned to V2.1.
V4_LEVEL_A_D_SPECS: tuple[CompleteV4LabelSpec, ...] = V4_LEVEL_A_D_SPECS_V2_1
V4_LEVEL_A_D_LABELS: tuple[str, ...] = V4_LEVEL_A_D_LABELS_V2_1
# The complete V4 head/registry remains 61-dimensional. This overlay is a
# training-policy decision for the current Formal release, not a registry
# mutation: these fields stay visible to the model but remain NaN/mask-false.
V4_TRAINING_DISABLED_LABELS: tuple[str, ...] = (
    "friction_regime",
    "friction_usage",
    "incipient_slip_flag",
)
V4_ACTIVE_TRAINING_LABELS_V2_1: tuple[str, ...] = tuple(
    name for name in V4_LEVEL_A_D_LABELS_V2_1 if name not in V4_TRAINING_DISABLED_LABELS
)
V4_ACTIVE_TRAINING_LABELS_V2_2: tuple[str, ...] = tuple(
    name for name in V4_LEVEL_A_D_LABELS_V2_2 if name not in V4_TRAINING_DISABLED_LABELS
)
V4_ACTIVE_TRAINING_LABELS: tuple[str, ...] = V4_ACTIVE_TRAINING_LABELS_V2_1
if any(
    len(labels) != 61 or len(active) != 58
    for labels, active in (
        (V4_LEVEL_A_D_LABELS_V2_1, V4_ACTIVE_TRAINING_LABELS_V2_1),
        (V4_LEVEL_A_D_LABELS_V2_2, V4_ACTIVE_TRAINING_LABELS_V2_2),
    )
):
    raise AssertionError("TacSense V4 requires 61 registry labels and 58 active training labels")
V4_LEVEL_A_D_SPEC_MAP: Mapping[str, CompleteV4LabelSpec] = {
    spec.name: spec for spec in V4_LEVEL_A_D_SPECS_V2_1
}
V4_LEVEL_A_D_SPEC_MAP_V2_1: Mapping[str, CompleteV4LabelSpec] = V4_LEVEL_A_D_SPEC_MAP
V4_LEVEL_A_D_SPEC_MAP_V2_2: Mapping[str, CompleteV4LabelSpec] = {
    spec.name: spec for spec in V4_LEVEL_A_D_SPECS_V2_2
}
V4_BINARY_LABELS = frozenset(spec.name for spec in V4_LEVEL_A_D_SPECS_V2_1 if spec.kind == "binary")
V4_CATEGORICAL_LABELS = frozenset(spec.name for spec in V4_LEVEL_A_D_SPECS_V2_1 if spec.kind == "categorical")
V4_MULTILABEL_LABELS = frozenset(spec.name for spec in V4_LEVEL_A_D_SPECS_V2_1 if spec.kind == "multilabel")
V4_VECTOR_LABELS = {
    spec.name: spec.dim for spec in V4_LEVEL_A_D_SPECS_V2_1 if spec.kind == "vector"
}
V4_SCALAR_LABELS = frozenset(
    spec.name for spec in V4_LEVEL_A_D_SPECS_V2_1
    if spec.kind not in {"binary", "categorical", "multilabel", "vector"}
)


_V4_REGISTRY_SPECS: Mapping[str, tuple[CompleteV4LabelSpec, ...]] = {
    V4_REGISTRY_ID_V2_1: V4_LEVEL_A_D_SPECS_V2_1,
    V4_REGISTRY_ID_V2_2: V4_LEVEL_A_D_SPECS_V2_2,
}
_V4_REGISTRY_VERSIONS: Mapping[str, str] = {
    V4_REGISTRY_ID_V2_1: V4_REGISTRY_VERSION_V2_1,
    V4_REGISTRY_ID_V2_2: V4_REGISTRY_VERSION_V2_2,
}


def get_complete_registry_specs(
    registry_id: str = V4_REGISTRY_ID_V2_1,
) -> tuple[CompleteV4LabelSpec, ...]:
    """Resolve one exact registry; cross-version label aliases are forbidden."""
    try:
        return _V4_REGISTRY_SPECS[str(registry_id)]
    except KeyError as error:
        raise ValueError(
            f"unknown V4 registry {registry_id!r}; allowed={sorted(_V4_REGISTRY_SPECS)}"
        ) from error


def complete_registry_document(
    registry_id: str = V4_REGISTRY_ID_V2_1,
) -> dict[str, object]:
    specs = get_complete_registry_specs(registry_id)
    labels = tuple(spec.name for spec in specs)
    active = tuple(name for name in labels if name not in V4_TRAINING_DISABLED_LABELS)
    return {
        "registry_id": registry_id,
        "version": _V4_REGISTRY_VERSIONS[registry_id],
        "authority": (
            "V4 complete label registry v2.1 historical authority"
            if registry_id == V4_REGISTRY_ID_V2_1
            else "V4 Phase-2 label registry v2.2 with explicit load-transfer semantic migration"
        ),
        "levels": {
            "A": "Sensor Intrinsic State",
            "B": "Contact Temporal State",
            "C": "Spatial Dynamics",
            "D": "Advanced Events",
        },
        "labels": [
            {
                "name": spec.name,
                "level": spec.level,
                "kind": spec.kind,
                "dim": spec.dim,
                "group": spec.group,
                "state": spec.state,
                "unit": spec.unit,
                "categories": list(spec.categories),
            }
            for spec in specs
        ],
        "active_training_labels": list(active),
        "training_disabled_labels": list(V4_TRAINING_DISABLED_LABELS),
    }
