from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from src.plp.config import default_data_root, ensure_dir
from src.plp.data.discover import IMAGE_EXTS
from src.plp.vision.face_preprocess import FacePreprocessResult, FacePreprocessor


FIELDNAMES = [
    "added_at",
    "component",
    "source_path",
    "crop_path",
    "status",
    "reject_reason",
    "train_eligible",
    "face_width_px",
    "face_height_px",
    "bbox_xyxy",
    "confidence",
    "yaw_proxy",
    "roll_deg",
    "blur_var",
    "blockiness",
    "detection_long_side",
    "detector",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add raw images into the face preference training gallery.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument(
        "--pool-root",
        type=Path,
        default=default_data_root() / "face_training_pool",
    )
    parser.add_argument("--component", type=str, default="")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--detector-long-sides", type=str, default="0,1280,1920")
    parser.add_argument("--min-confidence", type=float, default=0.55)
    parser.add_argument("--min-face-fraction", type=float, default=0.0015)
    parser.add_argument("--max-yaw-proxy", type=float, default=0.65)
    parser.add_argument("--min-blur-var", type=float, default=15.0)
    parser.add_argument("--max-blockiness", type=float, default=28.0)
    parser.add_argument("--min-face-px", type=int, default=80)
    parser.add_argument("--low-quality-face-px", type=int, default=120)
    parser.add_argument("--two-pass", action="store_true")
    parser.add_argument(
        "--delete-originals",
        action="store_true",
        help="Delete source image files only after a crop was saved into the training pool.",
    )
    return parser.parse_args()


def _parse_long_sides(value: str) -> tuple[int, ...]:
    items = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not items:
        raise ValueError("--detector-long-sides cannot be empty")
    return items


def _iter_images(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTS)


def _safe_component(value: str) -> str:
    value = value.strip() or datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    return safe[:80] or datetime.now().strftime("batch_%Y%m%d_%H%M%S")


def _unique_crop_path(target_dir: Path, source_path: Path) -> Path:
    crop_path = target_dir / f"{source_path.stem}.jpg"
    suffix = 1
    while crop_path.exists():
        crop_path = target_dir / f"{source_path.stem}_{suffix}.jpg"
        suffix += 1
    return crop_path


def _status_for_result(result: FacePreprocessResult, min_face_px: int, low_quality_face_px: int) -> tuple[str, str]:
    min_side = min(result.face_width_px, result.face_height_px)
    if min_side < min_face_px:
        return "rejected", "face_too_small"
    if min_side < low_quality_face_px:
        return "low_quality", "face_small_but_reviewable"
    return "usable", ""


def _row_without_crop(path: Path, component: str, status: str, reject_reason: str) -> dict[str, str | bool]:
    return {
        "added_at": datetime.now().isoformat(timespec="seconds"),
        "component": component,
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


def _append_rows(manifest_path: Path, rows: list[dict[str, object]]) -> None:
    exists = manifest_path.exists()
    with manifest_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    pool_root = ensure_dir(args.pool_root)
    manifest_path = pool_root / "manifest.csv"
    component = _safe_component(args.component)
    detector_long_sides = _parse_long_sides(args.detector_long_sides)

    if not input_root.exists():
        raise FileNotFoundError(f"Input folder not found: {input_root}")
    if pool_root.resolve() in input_root.parents or input_root == pool_root.resolve():
        raise RuntimeError("Refusing to add/delete images from inside the training pool itself.")

    crop_root = ensure_dir(pool_root / "crops" / component)
    target_dirs = {
        "usable": ensure_dir(crop_root / "usable"),
        "low_quality": ensure_dir(crop_root / "low_quality"),
        "rejected": ensure_dir(crop_root / "rejected"),
    }

    image_paths = _iter_images(input_root)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {input_root}")

    preprocessor = FacePreprocessor(
        output_size=args.image_size,
        min_confidence=args.min_confidence,
        min_face_fraction=args.min_face_fraction,
        max_yaw_proxy=args.max_yaw_proxy,
        min_blur_var=args.min_blur_var,
        max_blockiness=args.max_blockiness,
        two_pass=args.two_pass,
    )

    rows: list[dict[str, object]] = []
    delete_candidates: list[Path] = []
    counts = {"usable": 0, "low_quality": 0, "rejected": 0}
    for path in tqdm(image_paths, desc="add training images"):
        try:
            image = Image.open(path).convert("RGB")
        except (OSError, UnidentifiedImageError):
            rows.append(_row_without_crop(path, component, "rejected", "unreadable_image"))
            counts["rejected"] += 1
            continue

        result = preprocessor.process_image_multiscale(image, detector_long_sides)
        if result is None:
            rows.append(_row_without_crop(path, component, "rejected", "no_face_or_quality_filter"))
            counts["rejected"] += 1
            continue

        status, reject_reason = _status_for_result(result, args.min_face_px, args.low_quality_face_px)
        crop_path = _unique_crop_path(target_dirs[status], path)
        result.crop.save(crop_path, quality=95)
        counts[status] += 1
        delete_candidates.append(path)

        rows.append(
            {
                "added_at": datetime.now().isoformat(timespec="seconds"),
                "component": component,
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

    _append_rows(manifest_path, rows)

    deleted = 0
    if args.delete_originals:
        for path in delete_candidates:
            try:
                path.unlink()
                deleted += 1
            except FileNotFoundError:
                continue

    print(f"wrote_manifest={manifest_path}")
    print(f"component={component}")
    print(
        "total={total} usable={usable} low_quality={low_quality} rejected={rejected} deleted_originals={deleted}".format(
            total=len(rows),
            usable=counts["usable"],
            low_quality=counts["low_quality"],
            rejected=counts["rejected"],
            deleted=deleted,
        )
    )


if __name__ == "__main__":
    main()
