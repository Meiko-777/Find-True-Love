from __future__ import annotations

import argparse
import csv
import html
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import requests
import cv2
import numpy as np
import torch
from bs4 import BeautifulSoup
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from src.plp.config import DEFAULT_OUTPUT_ROOT, default_data_root, ensure_dir
from src.plp.models.face_regressor import FaceRegressor
from src.plp.train.face_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.plp.vision.face_preprocess import FacePreprocessor


@dataclass(frozen=True)
class LadiesListing:
    page: int
    display_name: str
    image_url: str
    profile_url: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Ladies.de listing cover images by face preference.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--pages", type=int, default=0, help="0 means auto-detect total pages from page 1.")
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Defaults to personal model if present, otherwise female base model.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=default_data_root() / "url_rank_cache")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--min-face-px", type=int, default=55)
    parser.add_argument("--max-face-blockiness", type=float, default=38.0)
    parser.add_argument("--max-upper-face-blockiness", type=float, default=36.0)
    parser.add_argument("--min-face-blur-var", type=float, default=12.0)
    parser.add_argument("--delay-sec", type=float, default=0.4)
    return parser.parse_args()


def _default_checkpoint() -> Path:
    personal = DEFAULT_OUTPUT_ROOT / "face_regressor_personal" / "best.pt"
    female = DEFAULT_OUTPUT_ROOT / "face_regressor_female" / "best.pt"
    return personal if personal.exists() else female


def _make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
            ),
            "Accept-Language": "de-DE,de;q=0.9,en;q=0.7",
        }
    )
    return session


def _initialize_ladies_session(session: requests.Session, url: str) -> str:
    response = session.get(url, timeout=30)
    response.raise_for_status()
    token_match = re.search(r"formdata\.append\('bytes', '([^']+)'", response.text)
    if not token_match:
        return response.text
    token = token_match.group(1)
    token_response = session.post(
        urljoin(url, "/writeJwsToken"),
        files={"bytes": (None, token)},
        headers={"Referer": url},
        timeout=30,
    )
    token_response.raise_for_status()
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def _url_for_page(base_url: str, page: int) -> str:
    if page <= 1:
        return base_url
    parsed = urlparse(base_url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query["page"] = str(page)
    return urlunparse(parsed._replace(query=urlencode(query)))


def _detect_total_pages(html_text: str) -> int:
    match = re.search(r"Seite\s+\d+\s+von\s+(\d+)", html_text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"Seite\s+von\s+(\d+)", html_text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    soup = BeautifulSoup(html_text, "html.parser")
    text = soup.get_text(" ", strip=True)
    match = re.search(r"Seite\s+(?:\d+\s+)?von\s+(\d+)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    page_numbers = []
    for anchor in soup.find_all("a", href=True):
        parsed = urlparse(anchor["href"])
        query = dict(parse_qsl(parsed.query))
        if "page" in query and query["page"].isdigit():
            page_numbers.append(int(query["page"]))
    return max(page_numbers) if page_numbers else 1


def _clean_display_name(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r",\s*München$", "", value, flags=re.IGNORECASE)
    value = re.sub(r",\s*Munich$", "", value, flags=re.IGNORECASE)
    return value or "unknown"


def _has_excluded_ts_marker(value: str) -> bool:
    """Return true for standalone TS markers, without matching words like Dates."""
    return re.search(r"(?i)(^|[^a-z])t\.?\s*s\.?([^a-z]|$)", value) is not None


def _parse_listings(html_text: str, page_url: str, page: int) -> list[LadiesListing]:
    soup = BeautifulSoup(html_text, "html.parser")
    listings: list[LadiesListing] = []
    seen: set[tuple[str, str]] = set()
    for card in soup.select(".ladies-card"):
        image = card.select_one("img.card-thumb-image")
        if image is None:
            continue
        image_url = image.get("src") or image.get("data-src")
        if not image_url:
            continue
        image_url = urljoin(page_url, image_url)
        display_name = _clean_display_name(image.get("alt") or image.get("title") or "")
        if _has_excluded_ts_marker(display_name):
            continue
        profile_anchor = card.select_one("a.card-link[href]") or card.find("a", href=True)
        profile_url = urljoin(page_url, profile_anchor["href"]) if profile_anchor else ""
        key = (display_name, image_url)
        if key in seen:
            continue
        seen.add(key)
        listings.append(
            LadiesListing(
                page=page,
                display_name=display_name,
                image_url=image_url,
                profile_url=profile_url,
            )
        )
    return listings


def _find_next_page_url(html_text: str, page_url: str) -> str | None:
    soup = BeautifulSoup(html_text, "html.parser")
    candidates: list[str] = []
    for anchor in soup.find_all("a", href=True):
        text = anchor.get_text(" ", strip=True).lower()
        href = anchor["href"]
        if "weiter" in text:
            candidates.append(urljoin(page_url, href))
    if not candidates:
        return None
    current = page_url
    for candidate in candidates:
        if candidate != current:
            return candidate
    return None


def _safe_filename(value: str, max_len: int = 90) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe[:max_len] or "item"


def _download_image(session: requests.Session, url: str, output_path: Path, referer: str) -> bool:
    response = session.get(url, headers={"Referer": referer}, timeout=40)
    if response.status_code != 200 or not response.content:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(response.content)
    try:
        with Image.open(output_path) as image:
            image.verify()
    except Exception:
        output_path.unlink(missing_ok=True)
        return False
    return True


def _load_model(checkpoint_path: Path, device: torch.device) -> FaceRegressor:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    backbone = checkpoint["args"]["backbone"]
    model = FaceRegressor(backbone, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _blockiness(gray: np.ndarray, block: int = 8) -> float:
    if gray.shape[0] < block * 2 or gray.shape[1] < block * 2:
        return 0.0
    vertical = np.abs(np.diff(gray[:, block::block].astype(np.float32), axis=1)).mean()
    horizontal = np.abs(np.diff(gray[block::block, :].astype(np.float32), axis=0)).mean()
    return float((vertical + horizontal) / 2.0)


def _face_region_quality(image: Image.Image, bbox_xyxy: tuple[int, int, int, int]) -> dict[str, float]:
    rgb = np.array(image.convert("RGB"))
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))
    face = rgb[y1:y2, x1:x2]
    if face.size == 0:
        return {"face_blockiness": 999.0, "upper_face_blockiness": 999.0, "face_blur_var": 0.0}
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    upper = gray[: max(1, gray.shape[0] // 2), :]
    return {
        "face_blockiness": _blockiness(gray),
        "upper_face_blockiness": _blockiness(upper),
        "face_blur_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def _crop_has_eye_features(crop: Image.Image) -> bool:
    rgb = np.array(crop.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    upper = gray[: max(1, gray.shape[0] * 3 // 5), :]
    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_eye_tree_eyeglasses.xml")
    eye_cascade = cv2.CascadeClassifier(cascade_path)
    if eye_cascade.empty():
        return True
    min_side = max(10, min(upper.shape[:2]) // 18)
    eyes = eye_cascade.detectMultiScale(
        upper,
        scaleFactor=1.08,
        minNeighbors=2,
        minSize=(min_side, min_side),
    )
    return len(eyes) >= 1


def _relative(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def _write_gallery(output_dir: Path, rows: list[dict[str, object]]) -> Path:
    cards = []
    for row in rows:
        crop_href = _relative(Path(str(row["copied_crop_path"])), output_dir)
        source_href = _relative(Path(str(row["copied_source_path"])), output_dir)
        profile_url = str(row.get("profile_url", ""))
        name = str(row.get("display_name", ""))
        rank = int(row["rank"])
        score = float(row["personal_score"])
        profile_link = (
            f'<a href="{html.escape(profile_url)}" target="_blank">profile</a>'
            if profile_url
            else ""
        )
        cards.append(
            f"""
            <article class="card">
              <a href="{html.escape(source_href)}" target="_blank">
                <img src="{html.escape(crop_href)}" alt="{html.escape(name)}">
              </a>
              <div class="meta">
                <div class="rank">#{rank:03d} · {score:+.4f}</div>
                <div class="name">{html.escape(name)}</div>
                <div class="links"><a href="{html.escape(source_href)}" target="_blank">source image</a> {profile_link}</div>
              </div>
            </article>
            """
        )
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Ladies URL Ranking</title>
  <style>
    body {{ margin:0; background:#111; color:#eee; font-family:"Segoe UI",Arial,sans-serif; }}
    header {{ position:sticky; top:0; z-index:10; padding:14px 20px; background:#111; border-bottom:1px solid #333; }}
    h1 {{ margin:0; font-size:20px; }}
    .sub {{ margin-top:4px; color:#aaa; font-size:13px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:16px; padding:18px; }}
    .card {{ background:#1b1b1b; border:1px solid #333; border-radius:10px; overflow:hidden; }}
    img {{ width:100%; aspect-ratio:1/1; object-fit:cover; display:block; background:#222; }}
    .meta {{ padding:10px 12px 12px; }}
    .rank {{ font-size:15px; font-weight:700; }}
    .name {{ margin:6px 0; color:#fff; overflow-wrap:anywhere; }}
    .links {{ font-size:12px; }}
    a {{ color:#7db8ff; text-decoration:none; margin-right:8px; }}
    a:hover {{ text-decoration:underline; }}
  </style>
</head>
<body>
  <header><h1>Ladies URL Ranking</h1><div class="sub">Top {len(rows)} cover images ranked by the current face model.</div></header>
  <main class="grid">{''.join(cards)}</main>
</body>
</html>
"""
    html_path = output_dir / "index.html"
    html_path.write_text(document, encoding="utf-8")
    return html_path


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint or _default_checkpoint()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / "rankings" / f"ladies_url_top_{args.top_n}_{timestamp}")
    output_dir = ensure_dir(output_dir)
    cache_dir = ensure_dir(args.cache_root / f"ladies_url_{timestamp}")
    raw_dir = ensure_dir(cache_dir / "raw")
    temp_crop_dir = ensure_dir(cache_dir / "crops")

    session = _make_session()
    first_html = _initialize_ladies_session(session, args.url)
    listings: list[LadiesListing] = []
    if args.pages > 0:
        page_plan: list[tuple[int, str, str | None]] = [(1, args.url, first_html)]
        total_pages = args.pages
        for page in range(2, total_pages + 1):
            page_plan.append((page, _url_for_page(args.url, page), None))
    else:
        total_pages = _detect_total_pages(first_html)
        if total_pages > 1:
            page_plan = [(1, args.url, first_html)]
            for page in range(2, total_pages + 1):
                page_plan.append((page, _url_for_page(args.url, page), None))
        else:
            page_plan = [(1, args.url, first_html)]
            current_url = args.url
            current_html = first_html
            seen_urls = {current_url}
            for page in range(2, 100):
                next_url = _find_next_page_url(current_html, current_url)
                if not next_url or next_url in seen_urls:
                    break
                seen_urls.add(next_url)
                response = session.get(next_url, timeout=30)
                response.raise_for_status()
                current_html = response.text
                page_plan.append((page, next_url, current_html))
                current_url = next_url
            total_pages = len(page_plan)
    print(f"pages={total_pages}")

    for page, page_url, planned_html in page_plan:
        if planned_html is not None:
            html_text = planned_html
        else:
            response = session.get(page_url, timeout=30)
            response.raise_for_status()
            html_text = response.text
        page_listings = _parse_listings(html_text, page_url, page)
        print(f"page={page} listings={len(page_listings)}")
        listings.extend(page_listings)
        if args.delay_sec > 0:
            time.sleep(args.delay_sec)

    unique: dict[str, LadiesListing] = {}
    for item in listings:
        unique[item.image_url] = item
    listings = list(unique.values())
    if not listings:
        raise RuntimeError("No listing cover images found.")

    downloaded: list[tuple[LadiesListing, Path]] = []
    for index, item in enumerate(tqdm(listings, desc="download covers"), start=1):
        suffix = Path(urlparse(item.image_url).path).suffix or ".jpg"
        image_path = raw_dir / f"{index:04d}_{_safe_filename(item.display_name)}{suffix}"
        if _download_image(session, item.image_url, image_path, item.profile_url or args.url):
            downloaded.append((item, image_path))

    if not downloaded:
        raise RuntimeError("No cover images downloaded successfully.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(checkpoint_path, device)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    preprocessor = FacePreprocessor(
        output_size=224,
        min_confidence=0.35,
        min_face_fraction=0.0005,
        max_yaw_proxy=0.90,
        min_blur_var=12.0,
        max_blockiness=38.0,
    )

    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for item, image_path in tqdm(downloaded, desc="detect and score"):
            image = Image.open(image_path).convert("RGB")
            result = preprocessor.process_image_multiscale(image, (0, 960, 1280, 1600, 1920), allow_haar_fallback=True)
            if result is None:
                continue
            if min(result.face_width_px, result.face_height_px) < args.min_face_px:
                continue
            quality = _face_region_quality(image, result.bbox_xyxy)
            if quality["face_blockiness"] > args.max_face_blockiness:
                continue
            if quality["upper_face_blockiness"] > args.max_upper_face_blockiness:
                continue
            if quality["face_blur_var"] < args.min_face_blur_var:
                continue
            crop_quality = _face_region_quality(result.crop, (0, 0, result.crop.width, result.crop.height))
            if crop_quality["upper_face_blockiness"] > args.max_upper_face_blockiness:
                continue
            if crop_quality["face_blur_var"] < args.min_face_blur_var:
                continue
            has_eye_features = _crop_has_eye_features(result.crop)
            if not has_eye_features:
                continue
            if result.detector == "haar" and (
                min(result.face_width_px, result.face_height_px) < 100
                or crop_quality["face_blur_var"] < 60.0
            ):
                continue
            crop_path = temp_crop_dir / image_path.name
            result.crop.save(crop_path, quality=95)
            tensor = transform(result.crop).unsqueeze(0).to(device)
            score = float(model(tensor).item())
            rows.append(
                {
                    "rank": 0,
                    "personal_score": score,
                    "display_name": item.display_name,
                    "page": item.page,
                    "profile_url": item.profile_url,
                    "image_url": item.image_url,
                    "raw_image_path": str(image_path),
                    "crop_path": str(crop_path),
                    "face_width_px": result.face_width_px,
                    "face_height_px": result.face_height_px,
                    "face_blockiness": quality["face_blockiness"],
                    "upper_face_blockiness": quality["upper_face_blockiness"],
                    "face_blur_var": quality["face_blur_var"],
                    "crop_upper_face_blockiness": crop_quality["upper_face_blockiness"],
                    "crop_face_blur_var": crop_quality["face_blur_var"],
                    "has_eye_features": has_eye_features,
                    "detector": result.detector,
                }
            )

    if not rows:
        raise RuntimeError("No usable faces were detected in downloaded cover images.")

    rows.sort(key=lambda row: float(row["personal_score"]), reverse=True)
    rows = rows[: args.top_n]
    crop_output_dir = ensure_dir(output_dir / "crops")
    source_output_dir = ensure_dir(output_dir / "sources")
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        score = float(row["personal_score"])
        name = _safe_filename(str(row["display_name"]))
        crop_src = Path(str(row["crop_path"]))
        raw_src = Path(str(row["raw_image_path"]))
        crop_dst = crop_output_dir / f"{rank:03d}_{score:+.4f}_{name}.jpg"
        raw_dst = source_output_dir / f"{rank:03d}_{score:+.4f}_{name}{raw_src.suffix.lower() or '.jpg'}"
        shutil.copy2(crop_src, crop_dst)
        shutil.copy2(raw_src, raw_dst)
        row["copied_crop_path"] = str(crop_dst)
        row["copied_source_path"] = str(raw_dst)

    csv_path = output_dir / "ranking.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    html_path = _write_gallery(output_dir, rows)

    if not args.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)

    print(f"checkpoint={checkpoint_path}")
    print(f"downloaded={len(downloaded)} usable_faces={len(rows)}")
    print(f"output_dir={output_dir}")
    print(f"ranking_csv={csv_path}")
    print(f"html_gallery={html_path}")


if __name__ == "__main__":
    main()
