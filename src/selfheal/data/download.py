"""Download the Sparkov credit-card fraud dataset from Kaggle.

Needs a Kaggle API token (~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY).

    pip install kaggle
    python -m selfheal.data.download
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from selfheal.config import get_config, resolve

DATASET = "kartik2112/fraud-detection"


def main() -> None:
    raw_dir = resolve(get_config()["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    if all((raw_dir / f).exists() for f in get_config()["data"]["raw_files"]):
        print("Sparkov files already present in", raw_dir)
        return
    cmd = ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(raw_dir), "--unzip"]
    print(" ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit("kaggle CLI not found: pip install kaggle, then add your API token.")
    print("Downloaded to", raw_dir)


if __name__ == "__main__":
    main()
