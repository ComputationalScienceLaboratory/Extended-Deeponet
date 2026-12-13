"""Restore and verify the Extended-DeepONets HDF5 supplements."""

import argparse
import hashlib
import re
import shutil
from pathlib import Path

try:
    import h5py
except ImportError:
    h5py = None


DEFAULT_DIR = Path(__file__).resolve().parents[1] / "results" / "hdf5"
CHUNK = 1024 * 1024


def extract(source, output):
    with source.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(
                f"{source} is a Git LFS pointer. Run "
                'git lfs pull --include="results/hdf5/**" in the repository '
                "or download the full HDF5 file."
            )

    with h5py.File(source, "r") as archive:
        number = str(archive.attrs["resource"])
        if number not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"Unknown resource number in {source}")
        if not isinstance(archive.get("files", getlink=True), h5py.HardLink):
            raise ValueError(f"Missing or linked /files group in {source}")
        files = archive["files"]
        if not isinstance(files, h5py.Group):
            raise ValueError(f"Expected a /files group in {source}")

        # Inspect links before opening any datasets. Only embedded bytes are read.
        names = []

        def inspect(name, link):
            if not isinstance(link, h5py.HardLink):
                raise ValueError(f"Unsupported link in {source}: {name}")
            if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
                       for part in name.split("/")):
                raise ValueError(f"Invalid file path in {source}: {name}")
            obj = files[name]
            if isinstance(obj, h5py.Group):
                return
            if (not isinstance(obj, h5py.Dataset) or obj.is_virtual or obj.external
                    or obj.ndim != 1 or obj.dtype != "uint8"):
                raise ValueError(f"Expected an embedded byte array: {name}")
            names.append(name)

        files.visititems_links(inspect)
        if len(names) != archive.attrs["file_count"] or not names:
            raise ValueError(f"File count mismatch in {source}")

        root = output / f"ESM_{number}"
        root.mkdir(parents=True, exist_ok=False)
        try:
            for name in names:
                obj = files[name]
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with dest.open("xb") as target:
                    for start in range(0, len(obj), CHUNK):
                        data = obj[start:start + CHUNK].tobytes()
                        target.write(data)
                        digest.update(data)
                if digest.hexdigest() != obj.attrs["sha256"]:
                    raise ValueError(f"SHA-256 mismatch in {source}: {name}")
        except BaseException:
            shutil.rmtree(root)
            raise
        print(f"Verified {len(names)} files in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", metavar="FILE", nargs="*", type=Path,
                        help="HDF5 files (default: all results/hdf5/ESM_*.h5)")
    parser.add_argument("--output", type=Path, default=Path("extracted"),
                        help="Parent of new ESM_1 through ESM_5 folders (default: extracted)")
    args = parser.parse_args()
    if h5py is None or not hasattr(h5py.Group, "visititems_links"):
        parser.error('Install h5py with python -m pip install "h5py>=3.11"')
    sources = args.files or sorted(DEFAULT_DIR.glob("ESM_*.h5"))
    if not sources:
        parser.error("No supplements found. Supply one or more HDF5 file paths.")
    try:
        for source in sources:
            extract(source, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
