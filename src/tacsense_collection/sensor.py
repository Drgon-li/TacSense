"""Sphere-4x scene geometry and normal-force readout."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import mujoco
import numpy as np

from tacsense.layout import CANONICAL_PITCH_M

SPHERE_MASS = 0.0002
SPHERE_ARMATURE = 0.0005

@dataclass(frozen=True)
class Sphere4xZSpec:
    cols: int = 8
    rows: int = 12
    pitch_m: float = CANONICAL_PITCH_M
    radius_m: float = 0.00025
    sub_offset_m: float = 0.00030
    per_sphere_stiffness_n_per_m: float = 87.5
    per_sphere_damping: float = 0.67
    joint_range_min_m: float = -0.00120
    joint_range_max_m: float = 0.00010
    timestep_s: float = 0.001
    approach_speed_scale: float = 1.0
    contact_solref_time: float = 0.0008
    contact_solref_dampratio: float = 1.0
    contact_solimp_min: float = 0.995
    contact_solimp_max: float = 0.9995
    contact_solimp_width: float = 0.0001
    front_offset_m: float = 0.0100

    @property
    def taxel_count(self) -> int:
        return self.cols * self.rows

    @property
    def sphere_count_per_array(self) -> int:
        return self.taxel_count * 4

    @property
    def sphere_count_bilateral(self) -> int:
        return self.sphere_count_per_array * 2

    @property
    def taxel_equivalent_stiffness_n_per_m(self) -> float:
        return 4.0 * self.per_sphere_stiffness_n_per_m

    @property
    def layout_envelope_m(self) -> float:
        return 2.0 * (self.sub_offset_m + self.radius_m)

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "cols": self.cols,
            "rows": self.rows,
            "pitch_m": self.pitch_m,
            "radius_m": self.radius_m,
            "sub_offset_m": self.sub_offset_m,
            "per_sphere_stiffness_n_per_m": self.per_sphere_stiffness_n_per_m,
            "per_sphere_damping": self.per_sphere_damping,
            "joint_range_min_m": self.joint_range_min_m,
            "joint_range_max_m": self.joint_range_max_m,
            "timestep_s": self.timestep_s,
            "approach_speed_scale": self.approach_speed_scale,
            "contact_solref_time": self.contact_solref_time,
            "contact_solref_dampratio": self.contact_solref_dampratio,
            "contact_solimp_min": self.contact_solimp_min,
            "contact_solimp_max": self.contact_solimp_max,
            "contact_solimp_width": self.contact_solimp_width,
            "front_offset_m": self.front_offset_m,
            "sphere_count_per_array": self.sphere_count_per_array,
            "sphere_count_bilateral": self.sphere_count_bilateral,
            "taxel_equivalent_stiffness_n_per_m": self.taxel_equivalent_stiffness_n_per_m,
            "stiffness_semantics": "four independent parallel Z springs; no shared carrier",
        }


def validate_sphere_spec(spec: Sphere4xZSpec) -> None:
    if spec.cols != 8 or spec.rows != 12:
        raise ValueError("V2.2 currently requires the canonical 8x12 layout")
    if 2.0 * (spec.sub_offset_m + spec.radius_m) > spec.pitch_m + 1.0e-12:
        raise ValueError("four-sphere layout crosses the taxel pitch")
    if spec.per_sphere_stiffness_n_per_m <= 0.0 or spec.per_sphere_damping < 0.0:
        raise ValueError("invalid independent sphere spring/damper")
    if spec.joint_range_min_m >= 0.0 or spec.joint_range_max_m <= spec.joint_range_min_m:
        raise ValueError("independent Z joint range must cross zero")
    if spec.timestep_s <= 0.0:
        raise ValueError("timestep must be positive")


@dataclass(frozen=True)
class SensorCentricSceneSpec:
    """Probe-only collector controls; no Sphere Release physics is duplicated.

    ``probe_geometry`` selects the controlled probe shape:
    - "sphere" (default, unchanged output): size = probe_radius_m;
    - "box": half extents ``probe_half_extents_m = (hx, hy, hz)``;
    - "cylinder": radius ``probe_radius_m``, half length ``probe_half_length_m``,
      axis ``probe_cylinder_axis`` ("x" or "z") applied via geom zaxis.

    ``probe_geom_euler_rad`` optionally rotates the probe geom (used for e.g. a
    45 deg yawed rectangle). The geom keeps the name "cube" so SphereOnlyReader
    object_geom resolution is unchanged.
    """

    probe_geometry: str = "sphere"
    probe_radius_m: float = 0.0030
    probe_half_extents_m: tuple[float, float, float] = (0.0030, 0.0015, 0.0030)
    probe_half_length_m: float = 0.0060
    probe_cylinder_axis: str = "x"
    probe_geom_euler_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    probe_mass_kg: float = 0.020
    probe_start_y_m: float = 0.00480
    probe_xy_range_m: float = 0.010
    probe_normal_range_m: float = 0.006
    probe_yaw_range_rad: float = 1.20
    probe_position_kp: float = 350.0
    probe_position_kv: float = 18.0


def _taxel_center(pad_x: float, pad_z: float, row: int, col: int, spec: Sphere4xZSpec):
    sensor_y = (row - 0.5 * (spec.rows - 1)) * spec.pitch_m
    sensor_x = (col - 0.5 * (spec.cols - 1)) * spec.pitch_m
    return pad_x - sensor_y, pad_z - sensor_x


def _sensor_panel_xml(spec: Sphere4xZSpec) -> str:
    """Build one fixed face with 384 independently compliant sphere geoms."""
    validate_sphere_spec(spec)
    front_y = 0.0
    backing_x = 0.5 * (spec.rows - 1) * spec.pitch_m + spec.radius_m + 0.0006
    backing_z = 0.5 * (spec.cols - 1) * spec.pitch_m + spec.radius_m + 0.0006
    sphere_center_y = front_y + 0.0003 - spec.radius_m
    sphere_mass = SPHERE_MASS / 4.0
    contact = (
        f'solref="{spec.contact_solref_time:.7f} {spec.contact_solref_dampratio:.7f}" '
        f'solimp="{spec.contact_solimp_min:.7f} {spec.contact_solimp_max:.7f} '
        f'{spec.contact_solimp_width:.7f}"'
    )
    offsets = (
        (-spec.sub_offset_m, -spec.sub_offset_m),
        (-spec.sub_offset_m, spec.sub_offset_m),
        (spec.sub_offset_m, -spec.sub_offset_m),
        (spec.sub_offset_m, spec.sub_offset_m),
    )
    lines = [
        '    <body name="sensor_mount" pos="0 0 0">',
        '      <geom name="sensor_frame" type="box" pos="0 -0.00150 0" '
        f'size="{backing_x:.7f} 0.00150 {backing_z:.7f}" '
        'contype="0" conaffinity="0" rgba="0.18 0.18 0.22 1"/>',
        f'      <geom name="sensor_backing" type="box" pos="0 {-0.00070:.7f} 0" '
        f'size="{backing_x:.7f} 0.00070 {backing_z:.7f}" '
        'contype="0" conaffinity="0" rgba="0.72 0.72 0.26 1"/>',
    ]
    for row in range(spec.rows):
        for col in range(spec.cols):
            base_x, base_z = _taxel_center(0.0, 0.0, row, col, spec)
            for sub, (offset_x, offset_z) in enumerate(offsets):
                lines.extend((
                    f'      <body name="sphere4z_body_L_r{row:02d}_c{col:02d}_s{sub}" '
                    f'pos="{base_x + offset_x:.7f} {sphere_center_y:.7f} {base_z + offset_z:.7f}">',
                    f'        <joint name="sphere4z_slide_L_r{row:02d}_c{col:02d}_s{sub}" '
                    'type="slide" axis="0 1 0" '
                    f'range="{spec.joint_range_min_m:.7f} {spec.joint_range_max_m:.7f}" '
                    f'stiffness="{spec.per_sphere_stiffness_n_per_m:.7f}" springref="0" '
                    f'damping="{spec.per_sphere_damping:.7f}" armature="{SPHERE_ARMATURE:.7f}"/>',
                    f'        <geom name="padsph4z_L_r{row:02d}_c{col:02d}_s{sub}" type="sphere" '
                    f'size="{spec.radius_m:.7f}" mass="{sphere_mass:.8f}" '
                    'contype="2" conaffinity="0" condim="4" friction="2 0.1 0.01" '
                    f'{contact} rgba="0.15 0.75 0.95 1"/>',
                    '      </body>',
                ))
    lines.extend((
        '      <site name="sensor_origin" pos="0 0.0003 0" size="0.00035" rgba="0 1 0 1"/>',
        '    </body>',
    ))
    return "\n".join(lines)


DEFAULT_FRONT_NORMAL_COSINE_MIN = 0.75


def classify_sensor_contact_normal(
    normal_world: np.ndarray | list[float],
    *,
    front_normal_cosine_min: float = DEFAULT_FRONT_NORMAL_COSINE_MIN,
) -> tuple[str, float]:
    """Classify sensor-facing, sidewall and backside contact without rewriting force."""
    threshold = float(front_normal_cosine_min)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("front normal cosine threshold must be in (0, 1]")
    normal = np.asarray(normal_world, dtype=np.float64).reshape(3)
    alignment = float(np.dot(normal, np.asarray([0.0, 1.0, 0.0])))
    if alignment >= threshold:
        return "front_face", alignment
    if alignment <= -threshold:
        return "backside", alignment
    return "sidewall", alignment


class SphereReadout:
    """Read one sensor side without clipping, abs, or zero-filling failures."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        side: str = "L",
        *,
        front_normal_cosine_min: float = DEFAULT_FRONT_NORMAL_COSINE_MIN,
    ):
        self.model = model
        self.data = data
        self.side = side
        self.front_normal_cosine_min = float(front_normal_cosine_min)
        if not 0.0 < self.front_normal_cosine_min <= 1.0:
            raise ValueError("invalid front normal cosine threshold")
        self.geom_info: dict[int, tuple[int, int]] = {}
        self.joint_info: dict[int, tuple[int, int]] = {}
        pattern = re.compile(rf"^padsph4z_{side}_r(\d{{2}})_c(\d{{2}})_s([0-3])$")
        for geom_id in range(int(model.ngeom)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            match = pattern.fullmatch(name)
            if match is None:
                continue
            row, col, sub = map(int, match.groups())
            taxel = col * 12 + row
            self.geom_info[geom_id] = (taxel, sub)
            body = int(model.geom_bodyid[geom_id])
            if int(model.body_jntnum[body]) > 0:
                joint = int(model.body_jntadr[body])
                self.joint_info[geom_id] = (
                    int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
                )
        if len(self.geom_info) != 384:
            raise ValueError(f"expected 384 sphere geoms, got {len(self.geom_info)}")


class CollectionSphereReader(SphereReadout):
    """Read front-face force from one or more controlled probe geoms.

    Physics object identity is retained for diagnostics only and never defines
    sensor components or patch supervision.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, *, front_normal_cosine_min: float):
        super().__init__(model, data, "L", front_normal_cosine_min=front_normal_cosine_min)
        self.object_geoms = {
            geom_id
            for geom_id in range(int(model.ngeom))
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith("probe_contact_")
        }
        if not self.object_geoms:
            raise ValueError("collection scene has no probe_contact_* geoms")

    def read(self) -> dict[str, Any]:
        per_force = np.zeros((96, 4), dtype=np.float64)
        per_signed = np.zeros((96, 4), dtype=np.float64)
        per_raw = np.zeros((96, 4), dtype=np.float64)
        per_side = np.zeros((96, 4), dtype=np.float64)
        per_back = np.zeros((96, 4), dtype=np.float64)
        travel = np.zeros((96, 4), dtype=np.float64)
        velocity = np.zeros((96, 4), dtype=np.float64)
        joint_force = np.zeros((96, 4), dtype=np.float64)
        gap = np.full((96, 4), np.nan, dtype=np.float64)
        alignment_map = np.full((96, 4), np.nan, dtype=np.float64)
        bottom = np.zeros((96, 4), dtype=bool)
        backing = np.zeros((96, 4), dtype=bool)
        sidewall = np.zeros((96, 4), dtype=bool)
        backside = np.zeros((96, 4), dtype=bool)
        front = np.zeros((96, 4), dtype=bool)
        per_source = {geom_id: 0.0 for geom_id in self.object_geoms}
        overlap = 0.0
        front_count = side_count = back_count = negative_count = relevant_count = 0

        for geom_id, (taxel, sub) in self.geom_info.items():
            qinfo = self.joint_info.get(geom_id)
            if qinfo is None:
                continue
            qadr, dadr = qinfo
            travel[taxel, sub] = float(self.data.qpos[qadr])
            velocity[taxel, sub] = float(self.data.qvel[dadr])
            joint_force[taxel, sub] = float(self.data.qfrc_passive[dadr])
            bottom[taxel, sub] = travel[taxel, sub] <= -0.00120 + 1.0e-8

        for contact_id in range(int(self.data.ncon)):
            contact = self.data.contact[contact_id]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            sphere = geom1 if geom1 in self.geom_info else geom2 if geom2 in self.geom_info else None
            if sphere is None:
                continue
            other = geom2 if sphere == geom1 else geom1
            taxel, sub = self.geom_info[sphere]
            if other in self.object_geoms:
                force6 = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(self.model, self.data, contact_id, force6)
                signed = float(force6[0])
                frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
                contact_class, alignment = classify_sensor_contact_normal(
                    frame[0], front_normal_cosine_min=self.front_normal_cosine_min
                )
                overlap = max(overlap, max(0.0, -float(contact.dist)))
                per_raw[taxel, sub] += signed
                alignment_map[taxel, sub] = alignment
                gap[taxel, sub] = float(contact.dist)
                relevant_count += 1
                if signed < -1.0e-12:
                    negative_count += 1
                if contact_class == "front_face":
                    front[taxel, sub] = True
                    front_count += 1
                    per_signed[taxel, sub] += signed
                    per_force[taxel, sub] += signed
                    per_source[other] += signed
                elif contact_class == "sidewall":
                    sidewall[taxel, sub] = True
                    side_count += 1
                    per_side[taxel, sub] += signed
                else:
                    backside[taxel, sub] = True
                    back_count += 1
                    per_back[taxel, sub] += signed
            else:
                other_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if any(token in other_name.lower() for token in ("back", "support", "floor", "base")):
                    backing[taxel, sub] = True
                else:
                    sidewall[taxel, sub] = True

        taxel_force = per_force.sum(axis=1)
        return {
            "per_sphere_force": per_force,
            "per_sphere_signed_force": per_signed,
            "per_sphere_travel": travel,
            "per_sphere_velocity": velocity,
            "per_sphere_joint_force": joint_force,
            "per_sphere_raw_contact_normal_force": per_raw,
            "per_sphere_sidewall_force": per_side,
            "per_sphere_backside_force": per_back,
            "per_sphere_normal_alignment": alignment_map,
            "front_face_contact": front,
            "sidewall_contact": sidewall,
            "backside_contact": backside,
            "backing_contact": backing,
            "sphere_bottom_out": bottom,
            "per_sphere_gap": gap,
            "per_taxel_force": taxel_force,
            "per_taxel_mean_travel": travel.mean(axis=1),
            "per_taxel_max_travel": travel.max(axis=1),
            "four_sphere_load_imbalance": np.divide(
                np.ptp(per_force, axis=1), np.maximum(np.abs(taxel_force), 1.0e-12)
            ),
            "solver_contact_overlap": overlap,
            "contact_count": relevant_count,
            "front_contact_count": front_count,
            "sidewall_contact_count": side_count,
            "backside_contact_count": back_count,
            "negative_contact_count": negative_count,
            "negative_taxel_count": int(np.count_nonzero(taxel_force < -1.0e-12)),
            "source_normal_force_n": float(per_signed.sum()),
            "source_front_normal_force_n": float(per_force.sum()),
            "source_contact_normal_force_all_n": float(per_raw.sum()),
            "source_sidewall_normal_force_n": float(per_side.sum()),
            "source_backside_normal_force_n": float(per_back.sum()),
            "taxel_normal_force_n": float(taxel_force.sum()),
            "per_source_front_force_n": np.asarray(
                [per_source[geom_id] for geom_id in sorted(self.object_geoms)], dtype=np.float64
            ),
        }
