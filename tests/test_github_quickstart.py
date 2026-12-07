"""Exercise the quick start with assets included in the source checkout."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def test_github_quickstart():
    root = Path(__file__).resolve().parents[1]
    output = subprocess.run(
        [
            sys.executable, "-m", "tacsense.cli", "--model", "tacsense_small",
            "--random-init", "--seed", "42",
            "--normalizer", "dataset/data/normalization.json",
            "--episode", "examples/load-release.h5", "--anchor", "120",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(output.stdout)
    assert result["model"] == "tacsense_small"
    assert result["initialization"] == "random"
    assert result["shape"] == [1, 128]
    token = np.asarray(result["token"])
    assert token.shape == (1, 128)
    assert np.isfinite(token).all()
