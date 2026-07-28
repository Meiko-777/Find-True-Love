from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from src.plp.config import default_data_root, ensure_dir


GOOGLE_DRIVE_FILE_ID = "1w0TorBfTIqbquQVd6k3h_77ypnrvfGwf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and extract SCUT-FBP5500.")
    parser.add_argument("--output-root", type=Path, default=default_data_root() / "SCUT-FBP5500")
    parser.add_argument("--keep-archive", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    archive_path = output_root.parent / "SCUT-FBP5500.zip"

    import gdown

    url = f"https://drive.google.com/uc?id={GOOGLE_DRIVE_FILE_ID}"
    print(f"download_url={url}")
    print(f"archive_path={archive_path}")
    gdown.download(url, str(archive_path), quiet=False)

    if not archive_path.exists() or archive_path.stat().st_size < 1_000_000:
        raise RuntimeError(f"Download failed or archive is too small: {archive_path}")

    print(f"extracting_to={output_root}")
    with zipfile.ZipFile(archive_path, "r") as zip_handle:
        zip_handle.extractall(output_root)

    if not args.keep_archive:
        archive_path.unlink(missing_ok=True)

    # Some archives contain a single nested folder. Keep it, but print it for the next command.
    children = [p for p in output_root.iterdir() if p.is_dir()]
    if len(children) == 1:
        print(f"dataset_root={children[0]}")
    else:
        print(f"dataset_root={output_root}")

    # Remove macOS metadata if present.
    metadata = output_root / "__MACOSX"
    if metadata.exists():
        shutil.rmtree(metadata)


if __name__ == "__main__":
    main()
