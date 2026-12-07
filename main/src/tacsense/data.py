"""Published Thin dataset and collected episode readers."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

import h5py
import numpy as np


class ThinDataset:
    """Read a 25-frame history and its anchor targets without duplicating windows."""

    def __init__(self, root, split):
        if split not in {"train", "val"}:
            raise ValueError("Choose train or val")
        self.root = Path(root).resolve()
        self._handles = OrderedDict()
        self._pid = None
        uri = (self.root / "thin_index.sqlite").as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            row = db.execute("SELECT value_json FROM metadata WHERE key='label_layout'").fetchone()
            self.layout = json.loads(row[0])
            self.episodes = {
                pk: (self._shard_path(shard), group)
                for pk, shard, group in db.execute(
                    "SELECT thin_episode_pk, shard_path, group_path FROM episodes WHERE split=?",
                    (split,),
                )
            }
            rows = db.execute(
                """SELECT w.thin_window_id, w.thin_episode_pk, w.start_frame, w.anchor_frame
                   FROM windows w JOIN episodes e ON e.thin_episode_pk=w.thin_episode_pk
                   WHERE e.split=? ORDER BY w.thin_window_id""",
                (split,),
            )
            count = db.execute(
                "SELECT count(*) FROM windows w JOIN episodes e ON "
                "e.thin_episode_pk=w.thin_episode_pk WHERE e.split=?", (split,),
            ).fetchone()[0]
            row_dtype = [(name, "<i8") for name in ("id", "episode", "start", "anchor")]
            self.windows = np.fromiter(rows, dtype=row_dtype, count=count)
        if not len(self.windows):
            raise ValueError("Dataset split is empty")

    def _shard_path(self, name):
        if Path(name).name != name or Path(name).suffix != ".h5":
            raise ValueError(f"Invalid shard name {name!r}")
        path = (self.root / name).resolve(strict=True)
        if path.parent != self.root:
            raise ValueError("Shard lies outside the dataset root")
        return path

    def __len__(self):
        return len(self.windows)

    def __getstate__(self):
        return {**self.__dict__, "_handles": OrderedDict(), "_pid": None}

    def __getitem__(self, index):
        window_id, episode, start, anchor = map(int, self.windows[index])
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        shard, group_name = self.episodes[episode]
        if shard not in self._handles:
            self._handles[shard] = h5py.File(shard, "r")
        self._handles.move_to_end(shard)
        if len(self._handles) > 4:
            self._handles.popitem(last=False)[1].close()
        group = self._handles[shard][group_name]
        force = group["tactile"][start:anchor + 1]
        valid = group["valid"][start:anchor + 1]
        if force.shape != (25, 96) or valid.shape != force.shape:
            raise ValueError(f"Invalid tactile history at window {window_id}")
        return {
            "window_id": window_id, "force_n": force, "valid_mask": valid,
            "targets": group["ad_targets"][anchor], "target_mask": group["ad_masks"][anchor],
        }

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


def read_episode_window(path, anchor=None):
    with h5py.File(path, "r") as episode:
        count = len(episode["tactile"])
        anchor = count - 1 if anchor is None else anchor
        if not 24 <= anchor < count:
            raise ValueError("Anchor needs 25 frames of history and must be within the episode")
        window = slice(anchor - 24, anchor + 1)
        force = episode["tactile"][window]
        valid = episode["valid"][window]
        timestamps = episode["timestamps_s"][window]
    if force.shape != (25, 96) or valid.shape != force.shape:
        raise ValueError("Invalid episode tactile history")
    if not np.allclose(np.diff(timestamps), 1 / 30, atol=1e-6, rtol=0):
        raise ValueError("Window timestamps do not follow the 30 Hz contract")
    return force, valid
