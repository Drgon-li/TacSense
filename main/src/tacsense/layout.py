"""Versioned, source-independent geometry constants for TacSense V4."""

from __future__ import annotations

import hashlib
import json

import numpy as np


V4_SCHEMA_VERSION = "tacsense_v4.0-draft"
V4_LAYOUT_VERSION = "sphere_only_8x12_pitch_1p2mm_v1"
CANONICAL_GRID_COLS = 8
CANONICAL_GRID_ROWS = 12
N_TAXELS = CANONICAL_GRID_COLS * CANONICAL_GRID_ROWS
SPHERES_PER_TAXEL = 4
N_SPHERES = N_TAXELS * SPHERES_PER_TAXEL
CANONICAL_PITCH_M = 0.0012
INDEX_FORMULA = "col * 12 + row"
COORDINATE_FRAME = "sensor_local_xy_m"
SENSOR_LOCAL_AXES = {
    "x": "taxel grid column direction",
    "y": "taxel grid row direction",
    "z": "outward surface normal",
}
SENSOR_LOCAL_BASIS_WORLD_LEFT = {
    "x": [0.0, 0.0, -1.0],
    "y": [-1.0, 0.0, 0.0],
    "z": [0.0, 1.0, 0.0],
}
WRENCH_FRAME = "sensor_local_xyz"
COP_FRAME = "sensor_local_xy"
VELOCITY_FRAME = "sensor_local_xyz"
SLIP_FRAME = "sensor_local_xy"


def canonical_taxel_coordinates(
    *,
    cols: int = CANONICAL_GRID_COLS,
    rows: int = CANONICAL_GRID_ROWS,
    pitch_m: float = CANONICAL_PITCH_M,
) -> np.ndarray:
    """Return the V4 8x12 column-major sensor-plane coordinate table in metres."""
    if cols * rows != N_TAXELS:
        raise ValueError(f"V4 requires exactly {N_TAXELS} taxels, got {cols}x{rows}")
    if pitch_m <= 0.0:
        raise ValueError("pitch_m must be positive")
    coordinates = np.empty((N_TAXELS, 2), dtype=np.float32)
    for col in range(cols):
        for row in range(rows):
            index = col * rows + row
            coordinates[index] = (
                (col - 0.5 * (cols - 1)) * pitch_m,
                (row - 0.5 * (rows - 1)) * pitch_m,
            )
    return coordinates


def coordinate_order_hash(coordinates: np.ndarray, *, index_formula: str = INDEX_FORMULA) -> str:
    """Hash shape, float32 coordinates and flat-index convention together."""
    values = np.asarray(coordinates, dtype="<f4")
    if values.shape not in {(N_TAXELS, 2), (N_TAXELS, 3)}:
        raise ValueError(f"coordinates must have shape ({N_TAXELS}, 2|3), got {values.shape}")
    digest = hashlib.sha256()
    digest.update(V4_SCHEMA_VERSION.encode("utf-8"))
    digest.update(index_formula.encode("utf-8"))
    digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


CANONICAL_TAXEL_COORDINATES = canonical_taxel_coordinates()
CANONICAL_COORDINATE_HASH = coordinate_order_hash(CANONICAL_TAXEL_COORDINATES)


def canonical_sphere_to_taxel_mapping() -> np.ndarray:
    """Return the fixed 384-sphere to 96-taxel aggregation map."""
    return np.repeat(np.arange(N_TAXELS, dtype=np.int32), SPHERES_PER_TAXEL)


def layout_contract() -> dict[str, object]:
    mapping = canonical_sphere_to_taxel_mapping()
    return {
        "version": V4_LAYOUT_VERSION,
        "taxel_count": N_TAXELS,
        "sphere_count": N_SPHERES,
        "spheres_per_taxel": SPHERES_PER_TAXEL,
        "grid_shape_cols_rows": [CANONICAL_GRID_COLS, CANONICAL_GRID_ROWS],
        "pitch_m": CANONICAL_PITCH_M,
        "flatten_index": INDEX_FORMULA,
        "coordinate_frame": COORDINATE_FRAME,
        "sensor_local_axes": SENSOR_LOCAL_AXES,
        "sensor_local_basis_world_left": SENSOR_LOCAL_BASIS_WORLD_LEFT,
        "wrench_frame": WRENCH_FRAME,
        "cop_frame": COP_FRAME,
        "velocity_frame": VELOCITY_FRAME,
        "slip_frame": SLIP_FRAME,
        "taxel_coordinate_hash": CANONICAL_COORDINATE_HASH,
        "sphere_to_taxel": mapping.tolist(),
    }


def layout_contract_hash() -> str:
    encoded = json.dumps(
        layout_contract(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


CANONICAL_SPHERE_TO_TAXEL = canonical_sphere_to_taxel_mapping()
CANONICAL_LAYOUT_HASH = layout_contract_hash()
