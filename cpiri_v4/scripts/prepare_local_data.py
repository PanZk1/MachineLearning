"""Copy existing trusted METR-LA files into ignored local paths; no downloads."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("CPiRi/datasets/METR-LA/data.dat", "DCRNN/data/metr-la.h5")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    source = args.workspace.expanduser().resolve()
    for relative in REQUIRED:
        src, dst = source / relative, ROOT / relative
        if not src.is_file():
            raise FileNotFoundError(f"Missing existing data file: {src}")
        if dst.exists():
            if digest(src) != digest(dst):
                raise FileExistsError(f"Refusing to replace different data: {dst}")
            print(f"Already present: {relative}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if digest(src) != digest(dst):
            raise RuntimeError(f"Copy verification failed: {relative}")
        print(f"Prepared ignored local data: {relative}")


if __name__ == "__main__":
    main()
