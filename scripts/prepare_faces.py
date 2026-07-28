from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tqdm import tqdm

from src.plp.config import default_data_root, ensure_dir
from src.plp.data.discover import discover_scored_images
from src.plp.vision.face_preprocess import FacePreprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare face crops from scored face datasets.")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=default_data_root() / "prepared_faces")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--include-prefixes",
        type=str,
        default="",
        help="Comma-separated filename prefixes to keep, e.g. AF,CF for SCUT female-only.",
    )
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--min-face-fraction", type=float, default=0.08)
    parser.add_argument("--max-yaw-proxy", type=float, default=0.55)
    parser.add_argument("--min-blur-var", type=float, default=25.0)
    parser.add_argument("--max-blockiness", type=float, default=18.0)
    parser.add_argument(
        "--two-pass",
        action="store_true",
        help="Run an extra Haar refinement pass after the first detection. Off by default for the MVP.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    crop_dir = ensure_dir(output_root / "crops")
    manifest_path = output_root / "manifest.csv"

    scored = discover_scored_images(args.source_root)
    include_prefixes = {item.strip().upper() for item in args.include_prefixes.split(",") if item.strip()}
    if include_prefixes:
        scored = [item for item in scored if item.image_path.name[:2].upper() in include_prefixes]
        if not scored:
            raise RuntimeError(f"No images matched include prefixes: {sorted(include_prefixes)}")

    preprocessor = FacePreprocessor(
        output_size=args.image_size,
        min_confidence=args.min_confidence,
        min_face_fraction=args.min_face_fraction,
        max_yaw_proxy=args.max_yaw_proxy,
        min_blur_var=args.min_blur_var,
        max_blockiness=args.max_blockiness,
        two_pass=args.two_pass,
    )

    rows: list[dict[str, str | float]] = []
    dropped = 0
    for item in tqdm(scored, desc="prepare faces"):
        result = preprocessor.process_path(item.image_path)
        if result is None:
            dropped += 1
            continue
        crop_name = item.image_path.stem + ".jpg"
        crop_path = crop_dir / crop_name
        suffix_index = 1
        while crop_path.exists():
            crop_path = crop_dir / f"{item.image_path.stem}_{suffix_index}.jpg"
            suffix_index += 1
        result.crop.save(crop_path, quality=95)
        rows.append(
            {
                "crop_path": str(crop_path.resolve()),
                "source_path": str(item.image_path.resolve()),
                "source_prefix": item.image_path.name[:2].upper(),
                "score": item.score,
                "confidence": result.confidence,
                "yaw_proxy": result.yaw_proxy,
                "roll_deg": result.roll_deg,
                "blur_var": result.blur_var,
                "blockiness": result.blockiness,
                "two_pass": args.two_pass,
            }
        )

    if not rows:
        raise RuntimeError("No usable face crops were produced.")

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote_manifest={manifest_path}")
    print(f"usable={len(rows)} dropped={dropped}")
    if include_prefixes:
        print(f"include_prefixes={','.join(sorted(include_prefixes))}")


if __name__ == "__main__":
    main()
