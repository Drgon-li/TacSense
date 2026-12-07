"""Native-to-formal V4 resampling and event-time mapping."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
from typing import Mapping, Any

import numpy as np

from tacsense.constants import V4_FRAME_PERIOD_S, V4_SAMPLE_RATE_HZ


@dataclass(frozen=True)
class ResamplingProvenance:
    native_sample_rate_hz: float
    target_sample_rate_hz: float
    method: str
    native_start_s: float
    native_end_s: float
    formal_start_s: float
    formal_end_s: float
    formal_frame_count: int
    source_timestamps_sha256: str
    max_cadence_error_s: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _timestamp_hash(timestamps_s: np.ndarray) -> str:
    values = np.asarray(timestamps_s, dtype="<f8")
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _formal_times(timestamps_s: np.ndarray, rate_hz: float) -> np.ndarray:
    start = float(np.ceil(timestamps_s[0] * rate_hz - 1.0e-9) / rate_hz)
    end = float(np.floor(timestamps_s[-1] * rate_hz + 1.0e-9) / rate_hz)
    if end < start:
        raise ValueError("native trace is shorter than one formal frame")
    count = int(np.floor((end - start) * rate_hz + 1.0e-7)) + 1
    return start + np.arange(count, dtype=np.float64) / rate_hz


def _nearest_indices(native_times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    right = np.searchsorted(native_times, target_times, side="left")
    right = np.clip(right, 0, len(native_times) - 1)
    left = np.clip(right - 1, 0, len(native_times) - 1)
    choose_left = np.abs(native_times[left] - target_times) <= np.abs(native_times[right] - target_times)
    return np.where(choose_left, left, right)


def _linear_resample(native_times: np.ndarray, values: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    flat = values.reshape(values.shape[0], -1).astype(np.float64)
    out = np.empty((len(target_times), flat.shape[1]), dtype=np.float64)
    for column in range(flat.shape[1]):
        out[:, column] = np.interp(target_times, native_times, flat[:, column])
    return out.reshape((len(target_times),) + values.shape[1:]).astype(values.dtype, copy=False)


def resample_to_rate(
    timestamps_native_s: np.ndarray,
    frame_series: Mapping[str, np.ndarray],
    *,
    target_rate_hz: float = V4_SAMPLE_RATE_HZ,
    nearest_keys: frozenset[str] = frozenset({"valid_mask", "controller_phase"}),
) -> tuple[np.ndarray, dict[str, np.ndarray], ResamplingProvenance]:
    native_times = np.asarray(timestamps_native_s, dtype=np.float64)
    if native_times.ndim != 1 or native_times.size < 2:
        raise ValueError("native timestamps require at least two frames")
    if not np.all(np.isfinite(native_times)) or not np.all(np.diff(native_times) > 0):
        raise ValueError("native timestamps must be finite and strictly increasing")
    target_times = _formal_times(native_times, float(target_rate_hz))
    nearest = _nearest_indices(native_times, target_times)
    output: dict[str, np.ndarray] = {}
    for key, values in frame_series.items():
        array = np.asarray(values)
        if array.shape[0] != native_times.size:
            raise ValueError(f"{key} has {array.shape[0]} frames; expected {native_times.size}")
        if key in nearest_keys or array.dtype == np.bool_ or np.issubdtype(array.dtype, np.integer):
            output[key] = array[nearest].copy()
        else:
            output[key] = _linear_resample(native_times, array, target_times)
    native_dt = np.diff(native_times)
    native_rate = 1.0 / float(np.median(native_dt))
    cadence_error = float(np.max(np.abs(np.diff(target_times) - 1.0 / target_rate_hz)))
    provenance = ResamplingProvenance(
        native_sample_rate_hz=native_rate,
        target_sample_rate_hz=float(target_rate_hz),
        method="linear_numeric_nearest_discrete_v1",
        native_start_s=float(native_times[0]),
        native_end_s=float(native_times[-1]),
        formal_start_s=float(target_times[0]),
        formal_end_s=float(target_times[-1]),
        formal_frame_count=int(target_times.size),
        source_timestamps_sha256=_timestamp_hash(native_times),
        max_cadence_error_s=cadence_error,
    )
    return target_times, output, provenance


def map_event_time(event_time_s: float, timestamps_30hz_s: np.ndarray) -> dict[str, float | int]:
    times = np.asarray(timestamps_30hz_s, dtype=np.float64)
    if times.ndim != 1 or times.size == 0 or not np.all(np.diff(times) > 0):
        raise ValueError("timestamps_30hz_s must be non-empty and increasing")
    event_time = float(event_time_s)
    right = int(np.searchsorted(times, event_time, side="left"))
    floor_index = int(np.clip(right - 1, 0, len(times) - 1))
    ceil_index = int(np.clip(right, 0, len(times) - 1))
    nearest_index = floor_index if abs(times[floor_index] - event_time) <= abs(times[ceil_index] - event_time) else ceil_index
    return {
        "event_time_s": event_time,
        "frame_floor": floor_index,
        "frame_ceil": ceil_index,
        "event_frame_index": nearest_index,
        "event_offset_frames": (event_time - float(times[nearest_index])) * V4_SAMPLE_RATE_HZ,
        "event_offset_s": event_time - float(times[nearest_index]),
    }


def map_events_to_30hz(events: list[Mapping[str, Any]], timestamps_30hz_s: np.ndarray) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        item = dict(event)
        item.setdefault("event_id", f"event-{index:05d}")
        item.update(map_event_time(float(item["event_time_s"]), timestamps_30hz_s))
        mapped.append(item)
    return mapped
