"""Collect a 30 Hz tactile episode from a fixed MuJoCo tactile pad."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np

from tacsense.layout import CANONICAL_LAYOUT_HASH

from .geometry import ProbeGeometrySpec, make_collection_scene
from .resampling import resample_to_rate
from .sensor import CollectionSphereReader, Sphere4xZSpec

PRESETS = ("load-release", "translate", "rotate")
CONTACT_N = 5e-5
SCENE = Sphere4xZSpec(radius_m=0.00022, per_sphere_damping=0.8)


def collect(preset, *, seed):
    """Run one trajectory and return its scene, sampled signals and quality metrics."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}")
    geometry = "rectangle" if preset == "rotate" else "sphere"
    xml = make_collection_scene(SCENE, ProbeGeometrySpec(geometry, "medium"))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    reader = CollectionSphereReader(model, data, front_normal_cosine_min=0.75)
    actuators = [model.actuator(name).id for name in (
        "probe_x_ctrl", "probe_normal_ctrl", "probe_z_ctrl", "probe_yaw_ctrl",
    )]
    target_n = 0.0017 if preset == "rotate" else 0.0013
    x_start, z_start = np.random.default_rng(seed).uniform(-2e-5, 2e-5, 2)
    normal = integral = 0.0
    consecutive_contact = 0
    approach_locked = False
    times, frames, evidence = [], [], []
    bottom_out = backing = 0
    dt = float(model.opt.timestep)
    for step in range(round(7.0 / dt) + 1):
        time = step * dt
        readout = reader.read()
        force = readout["source_front_normal_force_n"]
        z, yaw = z_start, 0.0
        if 0.5 <= time < 2.4:
            consecutive_contact = consecutive_contact + 1 if force > CONTACT_N else 0
            approach_locked = approach_locked or consecutive_contact >= 5
            if not approach_locked:
                normal -= 0.001 * dt
        elif 2.7 <= time < 6.0:
            load = np.clip((time - 2.7) / 0.9, 0, 1)
            unload = np.clip((6.0 - time) / 0.8, 0, 1)
            error = target_n * load * unload - force
            integral = np.clip(integral + error * dt, -1.0, 1.0)
            normal -= (0.08 * error + 0.02 * integral) * dt
        elif time >= 6.0:
            normal += 0.002 * dt
        progression = np.clip((time - 3.7) / 1.3, 0, 1)
        if preset == "translate":
            z -= 0.0012 * progression
        if preset == "rotate":
            yaw = 0.18 * progression
        normal = float(np.clip(normal, -0.0055, 0.0020))
        data.ctrl[actuators] = [x_start, normal, z, yaw]
        mujoco.mj_step(model, data)
        if step % max(1, round(0.005 / dt)):
            continue
        readout = reader.read()
        times.append(data.time)
        frames.append(readout["per_taxel_force"])
        evidence.append([
            readout["source_front_normal_force_n"], readout["source_sidewall_normal_force_n"],
            readout["source_backside_normal_force_n"], readout["solver_contact_overlap"],
            data.qpos[model.jnt_qposadr[model.joint("probe_z").id]],
            data.qpos[model.jnt_qposadr[model.joint("probe_yaw").id]],
        ])
        bottom_out += int(readout["sphere_bottom_out"].any())
        backing += int(readout["backing_contact"].any())
    timestamps, series, _ = resample_to_rate(
        np.asarray(times), {"tactile": np.asarray(frames), "evidence": np.asarray(evidence)},
    )
    tactile = series["tactile"].astype(np.float32)
    physics = series["evidence"]
    contact = physics[:, 0] > CONTACT_N
    if (
        not np.isfinite(tactile).all() or not np.isfinite(physics).all()
        or np.any(tactile < 0) or not np.any(contact) or len(tactile) < 25
        or contact[0] or contact[-1]
    ):
        raise RuntimeError("Episode failed finite, duration, or contact lifecycle checks")
    quality = {
        "contact_frames": int(contact.sum()),
        "sidewall_fraction_p95": float(np.percentile(physics[contact, 1] / physics[contact, 0], 95)),
        "overlap_p95_m": float(np.percentile(physics[contact, 3], 95)),
        "overlap_max_m": float(physics[:, 3].max()),
        "bottom_out_samples": bottom_out,
        "backing_contact_samples": backing,
    }
    if (
        quality["sidewall_fraction_p95"] > 0.01 or quality["overlap_p95_m"] > 0.00025
        or quality["overlap_max_m"] > 0.0005 or bottom_out or backing
    ):
        raise RuntimeError(f"Episode failed measured contact quality checks: {quality}")
    return xml, timestamps, tactile, physics, quality


def write_episode(path, preset, seed):
    xml, timestamps, tactile, physics, quality = collect(preset, seed=seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as episode:
        episode.attrs.update(
            schema_version="tacsense_collected_episode_v1", sample_rate_hz=30.0, force_unit="N",
            layout_hash=CANONICAL_LAYOUT_HASH, preset=preset, seed=seed, mujoco_version=mujoco.__version__,
            scene_sha256=hashlib.sha256(xml.encode()).hexdigest(),
            quality_json=json.dumps(quality, sort_keys=True),
        )
        episode.create_dataset("tactile", data=tactile, compression="gzip")
        episode.create_dataset("valid", data=np.ones_like(tactile, dtype=bool), compression="gzip")
        episode.create_dataset("timestamps_s", data=timestamps)
        episode.create_dataset("scene_xml", data=xml)
        evidence = episode.create_group("simulation_evidence")
        for name, column in zip((
            "front_force_n", "sidewall_force_n", "backside_force_n", "solver_overlap_m",
            "probe_z_m", "probe_yaw_rad",
        ), physics.T, strict=True):
            evidence.create_dataset(name, data=column)
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="load-release")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_episode(args.output, args.preset, args.seed)))


if __name__ == "__main__":
    main()
