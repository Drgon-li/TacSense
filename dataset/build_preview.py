"""Write a compact Parquet preview with one sampled row per selected episode."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

import h5py
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("preview/sample.parquet"))
    args = parser.parse_args()
    uri = (args.data.resolve() / "thin_index.sqlite").as_uri() + "?mode=ro&immutable=1"
    records = []
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for split in ("train", "val"):
            rows = db.execute(
                "SELECT episode_id, phenomenon_id, shard_path, group_path, frame_count "
                "FROM episodes WHERE split=? ORDER BY phenomenon_id, episode_id",
                (split,),
            )
            covered = set()
            for episode_id, phenomenon, shard, group, frames in rows:
                if phenomenon in covered:
                    continue
                covered.add(phenomenon)
                with h5py.File(args.data / shard, "r") as handle:
                    node = handle[group]
                    tactile = node["tactile"][:]
                    anchor = int(tactile.sum(axis=1).argmax())
                    records.append({
                        "split": split, "episode_id": episode_id, "protocol": phenomenon,
                        "episode_frames": frames, "frame_index": anchor,
                        "timestamp_s": float(node["timestamps_s"][anchor]),
                        "normal_force_n": tactile[anchor].tolist(),
                        "valid_taxels": int(node["valid"][anchor].sum()),
                    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), args.output, compression="zstd")


if __name__ == "__main__":
    main()
