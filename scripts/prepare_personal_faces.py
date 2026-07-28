from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from src.plp.config import default_data_root, ensure_dir
from src.plp.data.discover import IMAGE_EXTS
from src.plp.vision.face_preprocess import FacePreprocessor, FacePreprocessResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare personal raw images for face preference labeling."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=default_data_root() / "personal_faces")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--detector-long-sides",
        type=str,
        default="0,1280,1920",
        help="Comma-separated detection sizes. 0 means original size; other values resize full image for detection only.",
    )
    parser.add_argument("--min-confidence", type=float, default=0.55)
    parser.add_argument(
        "--min-face-fraction",
        type=float,
        default=0.0015,
        help="Low default supports full-body/small-face images; final quality is controlled by pixel thresholds.",
    )
    parser.add_argument("--max-yaw-proxy", type=float, default=0.65)
    parser.add_argument("--min-blur-var", type=float, default=15.0)
    parser.add_argument("--max-blockiness", type=float, default=28.0)
    parser.add_argument(
        "--min-face-px",
        type=int,
        default=80,
        help="Reject crops when detected raw face width/height is below this.",
    )
    parser.add_argument(
        "--low-quality-face-px",
        type=int,
        default=120,
        help="Below this but above min-face-px is saved as low_quality, not training-eligible by default.",
    )
    parser.add_argument("--two-pass", action="store_true")
    return parser.parse_args()


def _parse_long_sides(value: str) -> tuple[int, ...]:
    items = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        items.append(int(part))
    if not items:
        raise ValueError("--detector-long-sides cannot be empty")
    return tuple(items)


def _iter_images(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTS)


def _unique_crop_path(crop_dir: Path, source_path: Path) -> Path:
    crop_path = crop_dir / f"{source_path.stem}.jpg"
    suffix = 1
    while crop_path.exists():
        crop_path = crop_dir / f"{source_path.stem}_{suffix}.jpg"
        suffix += 1
    return crop_path


def _status_for_result(result: FacePreprocessResult, min_face_px: int, low_quality_face_px: int) -> tuple[str, str]:
    min_side = min(result.face_width_px, result.face_height_px)
    if min_side < min_face_px:
        return "rejected", "face_too_small"
    if min_side < low_quality_face_px:
        return "low_quality", "face_small_but_reviewable"
    return "usable", ""


def _blank_row(path: Path, status: str, reject_reason: str) -> dict[str, str | int | float | bool]:
    return {
        "source_path": str(path.resolve()),
        "crop_path": "",
        "status": status,
        "reject_reason": reject_reason,
        "train_eligible": False,
        "face_width_px": "",
        "face_height_px": "",
        "bbox_xyxy": "",
        "confidence": "",
        "yaw_proxy": "",
        "roll_deg": "",
        "blur_var": "",
        "blockiness": "",
        "detection_long_side": "",
        "detector": "",
    }


def main() -> None:
    args = parse_args()
    detector_long_sides = _parse_long_sides(args.detector_long_sides)
    output_root = ensure_dir(args.output_root)
    manifest_path = output_root / "manifest.csv"
    crop_root = ensure_dir(output_root / "crops")
    usable_dir = ensure_dir(crop_root / "usable")
    low_quality_dir = ensure_dir(crop_root / "low_quality")
    rejected_dir = ensure_dir(crop_root / "rejected")

    image_paths = _iter_images(args.input_root)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {args.input_root}")

    preprocessor = FacePreprocessor(
        output_size=args.image_size,
        min_confidence=args.min_confidence,
        min_face_fraction=args.min_face_fraction,
        max_yaw_proxy=args.max_yaw_proxy,
        min_blur_var=args.min_blur_var,
        max_blockiness=args.max_blockiness,
        two_pass=args.two_pass,
    )

    rows: list[dict[str, str | int | float | bool]] = []
    counts: Counter[str] = Counter()
    for path in tqdm(image_paths, desc="prepare personal faces"):
        try:
            image = Image.open(path).convert("RGB")
        except (OSError, UnidentifiedImageError):
            rows.append(_blank_row(path, "rejected", "unreadable_image"))
            counts["rejected"] += 1
            continue

        result = preprocessor.process_image_multiscale(image, detector_long_sides)
        if result is None:
            rows.append(_blank_row(path, "rejected", "no_face_or_quality_filter"))
            counts["rejected"] += 1
            continue

        status, reject_reason = _status_for_result(result, args.min_face_px, args.low_quality_face_px)
        target_dir = usable_dir if status == "usable" else low_quality_dir if status == "low_quality" else rejected_dir
        crop_path = _unique_crop_path(target_dir, path)
        result.crop.save(crop_path, quality=95)

        rows.append(
            {
                "source_path": str(path.resolve()),
                "crop_path": str(crop_path.resolve()),
                "status": status,
                "reject_reason": reject_reason,
                "train_eligible": status == "usable",
                "face_width_px": result.face_width_px,
                "face_height_px": result.face_height_px,
                "bbox_xyxy": " ".join(str(v) for v in result.bbox_xyxy),
                "confidence": result.confidence,
                "yaw_proxy": result.yaw_proxy,
                "roll_deg": result.roll_deg,
                "blur_var": result.blur_var,
                "blockiness": result.blockiness,
                "detection_long_side": result.detection_long_side,
                "detector": result.detector,
            }
        )
        counts[status] += 1

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote_manifest={manifest_path}")
    print(f"total={len(rows)} usable={counts['usable']} low_quality={counts['low_quality']} rejected={counts['rejected']}")


if __name__ == "__main__":
    main()
