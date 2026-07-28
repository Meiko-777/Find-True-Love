from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image
from tqdm import tqdm

from scripts.rank_ladies_url import _download_image, _has_excluded_ts_marker, _make_session
from scripts.rank_multi_url_demo import (
    DEFAULT_URLS,
    _browser_candidates,
    _default_chrome_path,
    _is_usable_url_face,
    scrape_eurogirls,
    scrape_ladies,
    scrape_markt,
    scrape_rotelaterne,
)
from src.plp.config import default_data_root, ensure_dir
from src.plp.vision.face_preprocess import FacePreprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape every page of the four demo sources and retain usable face crops for A/D learning."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=default_data_root() / "website_face_training_pool",
    )
    parser.add_argument("--delay-sec", type=float, default=0.15)
    parser.add_argument("--chrome-path", type=Path, default=_default_chrome_path())
    parser.add_argument("--browser-wait-sec", type=float, default=10.0)
    parser.add_argument("--min-face-px", type=int, default=45)
    return parser.parse_args()


def _read_existing(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row["image_url"]: row
        for row in rows
        if row.get("image_url") and row.get("crop_path") and Path(row["crop_path"]).exists()
    }


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError("No usable website faces are available.")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_root = ensure_dir(args.output_root)
    crop_dir = ensure_dir(output_root / "crops")
    manifest_path = output_root / "manifest.csv"

    session = _make_session()
    listings = []
    listings.extend(scrape_ladies(session, DEFAULT_URLS["ladies"], args.delay_sec))
    listings.extend(scrape_rotelaterne(session, DEFAULT_URLS["rotelaterne"]))
    if not _browser_candidates(args.chrome_path):
        raise RuntimeError("Chrome or Edge is required to collect all Eurogirls pages.")
    listings.extend(scrape_eurogirls(DEFAULT_URLS["eurogirls"], args.chrome_path, args.browser_wait_sec))
    listings.extend(scrape_markt(session, DEFAULT_URLS["markt"]))

    counts = Counter(item.site for item in listings)
    missing_sites = sorted(set(DEFAULT_URLS).difference(counts))
    if missing_sites:
        raise RuntimeError(
            "The website training pool was not updated because these sources returned no listings: "
            + ", ".join(missing_sites)
        )

    unique = {
        (item.site, item.image_url): item
        for item in listings
        if not _has_excluded_ts_marker(item.display_name)
    }
    listings = list(unique.values())
    print("listings_by_site=" + ", ".join(f"{site}:{count}" for site, count in sorted(counts.items())))
    print(f"total_unique_listings={len(listings)}")
    cache_dir = ensure_dir(
        default_data_root() / "url_training_cache" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    existing = _read_existing(manifest_path)
    current_rows: list[dict[str, object]] = []
    pending = []
    for item in listings:
        old = existing.get(item.image_url)
        if old is not None:
            current_rows.append(old)
        else:
            pending.append(item)
    print(f"cached_usable_faces={len(current_rows)}")
    print(f"new_listing_images_to_check={len(pending)}")

    preprocessor = FacePreprocessor(
        output_size=224,
        min_confidence=0.35,
        min_face_fraction=0.0005,
        max_yaw_proxy=0.90,
        min_blur_var=10.0,
        max_blockiness=38.0,
    )

    try:
        for index, item in enumerate(tqdm(pending, desc="download, detect and crop"), start=1):
            suffix = Path(urlparse(item.image_url).path).suffix or ".jpg"
            raw_path = cache_dir / f"{index:05d}_{item.site}{suffix}"
            if not _download_image(session, item.image_url, raw_path, item.profile_url or item.source_page_url):
                continue
            try:
                image = Image.open(raw_path).convert("RGB")
                result = preprocessor.process_image_multiscale(
                    image,
                    (0, 960, 1280, 1600, 1920),
                    allow_haar_fallback=False,
                )
                if result is None:
                    continue
                usable, quality = _is_usable_url_face(result, image, args.min_face_px)
                if not usable:
                    continue
                crop_id = hashlib.sha256(f"{item.site}\n{item.image_url}".encode("utf-8")).hexdigest()[:24]
                crop_path = crop_dir / f"{item.site}_{crop_id}.jpg"
                result.crop.save(crop_path, quality=95)
                current_rows.append(
                    {
                        "crop_path": str(crop_path.resolve()),
                        "train_eligible": True,
                        "status": "usable",
                        "site": item.site,
                        "display_name": item.display_name,
                        "page": item.page,
                        "profile_url": item.profile_url,
                        "source_page_url": item.source_page_url,
                        "image_url": item.image_url,
                        "detector": result.detector,
                        "detector_confidence": result.confidence,
                        "face_width_px": result.face_width_px,
                        "face_height_px": result.face_height_px,
                        **quality,
                    }
                )
            except Exception as exc:
                print(f"image_skipped={item.image_url} reason={exc}")
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    # Retain historical crops because old A/D comparisons refer to their paths.
    current_urls = {str(row.get("image_url", "")) for row in current_rows}
    for image_url, old in existing.items():
        if image_url not in current_urls:
            current_rows.append(old)

    deduplicated = {str(row["crop_path"]): row for row in current_rows}
    rows = list(deduplicated.values())
    _write_manifest(manifest_path, rows)
    usable_counts = Counter(str(row.get("site", "unknown")) for row in rows)
    print("usable_faces_by_site=" + ", ".join(f"{site}:{count}" for site, count in sorted(usable_counts.items())))
    print(f"usable_faces_total={len(rows)}")
    print(f"wrote_manifest={manifest_path}")


if __name__ == "__main__":
    main()
