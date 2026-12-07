"""Probe geometry adapter for the frozen Sphere-4x sensor scene.

Only the controlled object changes. Sphere geometry, joints, contact settings,
timestep and 384-to-96 mapping are inherited unchanged from the frozen source.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .sensor import Sphere4xZSpec, SensorCentricSceneSpec, validate_sphere_spec, _sensor_panel_xml


@dataclass(frozen=True)
class ProbeGeometrySpec:
    geometry: str
    size_bin: str
    multi_object_composition: str = "single"
    mass_kg: float = 0.020
    friction: float = 2.0
    initial_sensor_xy_m: tuple[float, float] = (0.0, 0.0)


_FOOTPRINT_RADIUS = {"small": 0.0014, "medium": 0.0028, "large": 0.0048}


def _probe_geoms(spec: ProbeGeometrySpec) -> tuple[str, float, str]:
    radius = _FOOTPRINT_RADIUS[spec.size_bin]
    common = (
        f'mass="{spec.mass_kg:.8f}" contype="1" conaffinity="2" condim="4" '
        f'friction="{spec.friction:.6f} 0.1 0.01" rgba="0.92 0.30 0.18 1"'
    )
    if spec.multi_object_composition == "symmetric_dual":
        offset = max(0.0018, 0.72 * radius)
        ball = min(radius * 0.45, 0.0015)
        geoms = "\n".join(
            f'      <geom name="probe_contact_{index}" type="sphere" '
            f'pos="{sign * offset:.7f} 0 0" size="{ball:.7f}" {common}/>'
            for index, sign in enumerate((-1.0, 1.0))
        )
        return geoms, ball, ""
    if spec.multi_object_composition == "asymmetric_dual_patch":
        # V4.2 pilot-only geometry holdout: two deliberately unequal rigid
        # contacts.  The asymmetry is physical (offset and radius), not a
        # label-side or rendering-only transformation.
        offset = max(0.0019, 0.74 * radius)
        left_radius = min(radius * 0.48, 0.00145)
        right_radius = min(radius * 0.31, 0.00095)
        geoms = "\n".join((
            f'      <geom name="probe_contact_0" type="sphere" '
            f'pos="{-offset:.7f} 0 0" size="{left_radius:.7f}" {common}/>',
            f'      <geom name="probe_contact_1" type="sphere" '
            f'pos="{0.78 * offset:.7f} {left_radius-right_radius:.7f} {0.22 * offset:.7f}" '
            f'size="{right_radius:.7f}" {common}/>',
        ))
        return geoms, left_radius, ""
    if spec.multi_object_composition != "single":
        raise NotImplementedError(
            f"sample scene does not implement {spec.multi_object_composition!r}"
        )
    if spec.geometry == "sphere":
        element = f'type="sphere" size="{radius:.7f}"'
        normal_extent = radius
    elif spec.geometry == "flat_disk":
        normal_extent = 0.00070
        element = f'type="cylinder" size="{radius:.7f} {normal_extent:.7f}" zaxis="0 1 0"'
    elif spec.geometry == "rectangle":
        normal_extent = 0.00080
        element = f'type="box" size="{radius:.7f} {normal_extent:.7f} {0.58 * radius:.7f}"'
    elif spec.geometry == "ellipse":
        normal_extent = 0.00080
        element = f'type="ellipsoid" size="{radius:.7f} {normal_extent:.7f} {0.55 * radius:.7f}"'
    elif spec.geometry == "cylinder":
        normal_extent = min(0.00125, 0.50 * radius)
        element = f'type="cylinder" size="{normal_extent:.7f} {radius:.7f}" zaxis="1 0 0"'
    elif spec.geometry == "capsule":
        normal_extent = min(0.00120, 0.48 * radius)
        half = max(radius - normal_extent, 0.00030)
        element = f'type="capsule" size="{normal_extent:.7f} {half:.7f}" zaxis="1 0 0"'
    elif spec.geometry == "edge_wedge":
        # A rigid rectangular indenter tilted about sensor X presents one
        # physical edge. It is metadata as edge_wedge, not material softness.
        normal_extent = 0.00085 + math.sin(math.radians(25.0)) * 0.45 * radius
        element = (
            f'type="box" size="{radius:.7f} 0.0008500 {0.45 * radius:.7f}" '
            'euler="0 0 0.4363323"'
        )
    elif spec.geometry == "rounded_edge":
        normal_extent = min(0.00140, 0.55 * radius)
        half = max(radius - normal_extent, 0.00030)
        element = f'type="capsule" size="{normal_extent:.7f} {half:.7f}" zaxis="0 0 1"'
    elif spec.geometry == "rounded_rectangle":
        # A rigid flat rounded rectangle built from one central box and two
        # end cylinders at a common contact plane.  This is not an alias for
        # the historical capsule geometry.
        normal_extent = 0.00080
        corner_radius = max(0.00045, 0.38 * radius)
        half_center = max(radius - corner_radius, 0.00035)
        geoms = "\n".join((
            f'      <geom name="probe_contact_0" type="box" '
            f'size="{half_center:.7f} {normal_extent:.7f} {corner_radius:.7f}" {common}/>',
            f'      <geom name="probe_contact_1" type="cylinder" '
            f'pos="{-half_center:.7f} 0 0" size="{corner_radius:.7f} {normal_extent:.7f}" '
            f'zaxis="0 1 0" {common}/>',
            f'      <geom name="probe_contact_2" type="cylinder" '
            f'pos="{half_center:.7f} 0 0" size="{corner_radius:.7f} {normal_extent:.7f}" '
            f'zaxis="0 1 0" {common}/>',
        ))
        return geoms, normal_extent, ""
    elif spec.geometry == "triangular_prism":
        # Convex triangular prism, extruded along sensor-local Y (world X in
        # this scene).  Its pointed footprint is a true unseen shape family.
        normal_extent = 0.00095
        half_width = max(0.00060, 0.55 * radius)
        half_length = max(0.00120, radius)
        vertices = []
        for along in (-half_length, half_length):
            vertices.extend((
                (along, 0.00035, -half_width),
                (along, 0.00035, half_width),
                (along, -normal_extent, 0.0),
            ))
        vertex_text = " ".join(f"{x:.7f} {y:.7f} {z:.7f}" for x, y, z in vertices)
        faces = (
            (0, 2, 1), (3, 4, 5),
            (0, 1, 4), (0, 4, 3),
            (1, 2, 5), (1, 5, 4),
            (2, 0, 3), (2, 3, 5),
        )
        face_text = " ".join(str(index) for face in faces for index in face)
        asset = f'    <mesh name="v42_triangular_prism" vertex="{vertex_text}" face="{face_text}"/>'
        element = 'type="mesh" mesh="v42_triangular_prism"'
    else:
        raise ValueError(f"unknown probe geometry: {spec.geometry}")
    return f'      <geom name="probe_contact_0" {element} {common}/>', normal_extent, locals().get("asset", "")


def make_collection_scene(
    sphere_spec: Sphere4xZSpec,
    probe_spec: ProbeGeometrySpec,
    *,
    controls: SensorCentricSceneSpec = SensorCentricSceneSpec(),
) -> str:
    validate_sphere_spec(sphere_spec)
    geoms, normal_extent, assets = _probe_geoms(probe_spec)
    # Sphere top is sensor-local Z=0 at world Y=0.0003. The probe starts with
    # a 1.5 mm air gap, independent of its normal extent.
    start_y = 0.0003 + 0.0015 + normal_extent
    # sensor X is world -Z; sensor Y is world -X.
    sensor_x, sensor_y = probe_spec.initial_sensor_xy_m
    start_world_x = -sensor_y
    start_world_z = -sensor_x
    return f'''<mujoco model="tacsense_v4_phenomenon_v2_1">
  <compiler angle="radian" autolimits="true"/>
  <option integrator="implicitfast" timestep="{sphere_spec.timestep_s:.7f}" gravity="0 0 0"/>
  <size memory="1024M"/>
  <default><joint damping="0.02"/><geom condim="4" friction="2 0.1 0.01"/></default>
  <asset>
{assets}
  </asset>
  <worldbody>
    <light name="key" pos="0 0.02 0.03" dir="0 -0.5 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="sensor_overview" pos="0.018 0.018 0.018" xyaxes="-1 1 0 -0.4 -0.4 1"/>
{_sensor_panel_xml(sphere_spec)}
    <body name="probe" pos="{start_world_x:.7f} {start_y:.7f} {start_world_z:.7f}">
      <joint name="probe_x" type="slide" axis="1 0 0" range="{-controls.probe_xy_range_m:.7f} {controls.probe_xy_range_m:.7f}"/>
      <joint name="probe_normal" type="slide" axis="0 1 0" range="{-controls.probe_normal_range_m:.7f} {controls.probe_normal_range_m:.7f}"/>
      <joint name="probe_z" type="slide" axis="0 0 1" range="{-controls.probe_xy_range_m:.7f} {controls.probe_xy_range_m:.7f}"/>
      <joint name="probe_yaw" type="hinge" axis="0 1 0" range="{-controls.probe_yaw_range_rad:.7f} {controls.probe_yaw_range_rad:.7f}"/>
{geoms}
      <site name="probe_center" pos="0 0 0" size="0.00025" rgba="1 0 0 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="probe_x_ctrl" joint="probe_x" kp="{controls.probe_position_kp:.7f}" kv="{controls.probe_position_kv:.7f}" ctrlrange="{-controls.probe_xy_range_m:.7f} {controls.probe_xy_range_m:.7f}"/>
    <position name="probe_normal_ctrl" joint="probe_normal" kp="{controls.probe_position_kp:.7f}" kv="{controls.probe_position_kv:.7f}" ctrlrange="{-controls.probe_normal_range_m:.7f} {controls.probe_normal_range_m:.7f}"/>
    <position name="probe_z_ctrl" joint="probe_z" kp="{controls.probe_position_kp:.7f}" kv="{controls.probe_position_kv:.7f}" ctrlrange="{-controls.probe_xy_range_m:.7f} {controls.probe_xy_range_m:.7f}"/>
    <position name="probe_yaw_ctrl" joint="probe_yaw" kp="{controls.probe_position_kp * 0.001:.7f}" kv="{controls.probe_position_kv * 0.001:.7f}" ctrlrange="{-controls.probe_yaw_range_rad:.7f} {controls.probe_yaw_range_rad:.7f}"/>
  </actuator>
</mujoco>'''
