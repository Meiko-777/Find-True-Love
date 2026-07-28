from __future__ import annotations

import argparse
import csv
import html
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import requests
import torch
from bs4 import BeautifulSoup
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from scripts.rank_ladies_url import (
    _crop_has_eye_features,
    _default_checkpoint,
    _detect_total_pages,
    _download_image,
    _face_region_quality,
    _has_excluded_ts_marker,
    _initialize_ladies_session,
    _load_model,
    _make_session,
    _parse_listings,
    _relative,
    _safe_filename,
    _url_for_page,
)
from src.plp.config import DEFAULT_OUTPUT_ROOT, default_data_root, ensure_dir
from src.plp.train.face_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.plp.vision.face_preprocess import FacePreprocessor


DEFAULT_URLS = {
    "ladies": "https://www.ladies.de/80809-muenchen/sex-anzeigen/alter:,28?umkreis=20",
    "rotelaterne": (
        "https://www.rotelaterne.de/sex-kontakte?"
        "quick_ort_plz=M%C3%BCnchen&quick_umkreis=1&hidden_umkreis=20&"
        "latitude=48.1452&longitude=11.5668&reid=52&region_size=&page=1&ts="
    ),
    "eurogirls": "https://www.eurogirlsescort.com/escorts/munich/f/verified/age-to-30/",
    "markt": "https://erotik.markt.de/muenchen/anzeigen/sie-sucht-ihn/?attr_lt_agecontacts=30&page=2",
}


@dataclass(frozen=True)
class MultiListing:
    site: str
    page: int
    display_name: str
    image_url: str
    profile_url: str
    source_page_url: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo: scrape 4 supported listing URLs and rank face covers.")
    parser.add_argument("--top-n", type=int, default=80)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=default_data_root() / "url_rank_cache")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--delay-sec", type=float, default=0.15)
    parser.add_argument("--skip-eurogirls", action="store_true")
    parser.add_argument(
        "--require-all-sites",
        action="store_true",
        help="Fail instead of producing a partial result when any configured site returns no listings.",
    )
    parser.add_argument("--chrome-path", type=Path, default=_default_chrome_path())
    parser.add_argument("--browser-wait-sec", type=float, default=10.0)
    parser.add_argument("--min-face-px", type=int, default=45)
    return parser.parse_args()


def _default_chrome_path() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _browser_candidates(preferred: Path) -> list[Path]:
    candidates = [
        preferred,
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    seen: set[str] = set()
    result: list[Path] = []
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen or not candidate.exists():
            continue
        seen.add(key)
        result.append(candidate)
    return result


def _clean_text(value: str, max_len: int = 140) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    return value[:max_len].strip() or "unknown"


def _url_with_query_value(url: str, key: str, value: int) -> str:
    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query[key] = str(value)
    return urlunparse(parsed._replace(query=urlencode(query)))


def scrape_ladies(session: requests.Session, url: str, delay_sec: float) -> list[MultiListing]:
    first_html = _initialize_ladies_session(session, url)
    total_pages = _detect_total_pages(first_html)
    page_plan: list[tuple[int, str, str | None]] = [(1, url, first_html)]
    for page in range(2, total_pages + 1):
        page_plan.append((page, _url_for_page(url, page), None))

    listings: list[MultiListing] = []
    for page, page_url, planned_html in page_plan:
        if planned_html is None:
            response = session.get(page_url, timeout=30)
            response.raise_for_status()
            html_text = response.text
        else:
            html_text = planned_html
        parsed = _parse_listings(html_text, page_url, page)
        print(f"site=ladies page={page}/{total_pages} listings={len(parsed)}")
        for item in parsed:
            listings.append(
                MultiListing(
                    site="ladies",
                    page=item.page,
                    display_name=item.display_name,
                    image_url=item.image_url,
                    profile_url=item.profile_url,
                    source_page_url=page_url,
                )
            )
        if delay_sec > 0:
            time.sleep(delay_sec)
    return listings


def _detect_rotelaterne_total_pages(soup: BeautifulSoup) -> int:
    pages = [1]
    for anchor in soup.find_all("a", href=True):
        query = dict(parse_qsl(urlparse(anchor["href"]).query, keep_blank_values=True))
        value = query.get("page", "")
        if value.isdigit():
            pages.append(int(value))
    return max(pages)


def _parse_rotelaterne_page(html_text: str, page_url: str, page_num: int) -> list[MultiListing]:
    soup = BeautifulSoup(html_text, "html.parser")
    listings: list[MultiListing] = []
    for card in soup.select("div.ad"):
        image = card.select_one('img[src*="moser_media"]')
        if image is None:
            continue
        image_url = image.get("src") or ""
        if not image_url:
            continue
        anchor = card.select_one("a[href]")
        title = image.get("alt") or image.get("title") or card.get_text(" ", strip=True)
        if _has_excluded_ts_marker(title):
            continue
        listings.append(
            MultiListing(
                site="rotelaterne",
                page=page_num,
                display_name=_clean_text(title),
                image_url=urljoin(page_url, image_url),
                profile_url=urljoin(page_url, anchor["href"]) if anchor else "",
                source_page_url=page_url,
            )
        )
    return listings


def scrape_rotelaterne(session: requests.Session, url: str) -> list[MultiListing]:
    first_url = _url_with_query_value(url, "page", 1)
    response = session.get(first_url, timeout=40)
    response.raise_for_status()
    first_html = response.text
    total_pages = _detect_rotelaterne_total_pages(BeautifulSoup(first_html, "html.parser"))
    listings: list[MultiListing] = []
    for page_num in range(1, total_pages + 1):
        page_url = _url_with_query_value(url, "page", page_num)
        if page_num == 1:
            html_text = first_html
        else:
            response = session.get(page_url, timeout=40)
            response.raise_for_status()
            html_text = response.text
        page_listings = _parse_rotelaterne_page(html_text, page_url, page_num)
        print(f"site=rotelaterne page={page_num}/{total_pages} listings={len(page_listings)}")
        listings.extend(page_listings)
    print(f"site=rotelaterne listings={len(listings)}")
    return listings


def _eurogirls_page_url(base_url: str, page: int) -> str:
    if page <= 1:
        return base_url
    return _url_with_query_value(base_url, "profile-paginator-page", page)


def _detect_eurogirls_total_pages(soup: BeautifulSoup) -> int:
    pages = [1]
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        if "profile-paginator-page=" not in href:
            continue
        query = dict(parse_qsl(urlparse(href).query))
        value = query.get("profile-paginator-page", "")
        if value.isdigit():
            pages.append(int(value))
    return max(pages)


def _parse_eurogirls_page(html_text: str, page_url: str, page_num: int) -> list[MultiListing]:
    soup = BeautifulSoup(html_text, "html.parser")
    listings: list[MultiListing] = []
    for anchor in soup.select('a.item[href^="/escort/"], a.item[href*="/escort/"]'):
        image = anchor.select_one('.profile-image img[src*="/media/images/preview/"]')
        if image is None:
            image = anchor.select_one('img[src*="/media/images/preview/200x296/"]')
        if image is None:
            continue
        image_url = image.get("src") or ""
        if not image_url:
            continue
        raw_name = image.get("alt") or anchor.get_text(" ", strip=True)
        name = _clean_eurogirls_name(raw_name)
        if _has_excluded_ts_marker(raw_name) or _has_excluded_ts_marker(name):
            continue
        listings.append(
            MultiListing(
                site="eurogirls",
                page=page_num,
                display_name=name,
                image_url=urljoin(page_url, image_url),
                profile_url=urljoin(page_url, anchor["href"]),
                source_page_url=page_url,
            )
        )
    return listings


def _load_all_eurogirls_pages(
    page,
    first_url: str,
    first_html: str,
    wait_sec: float,
    wait_until: str,
    timeout_ms: int,
) -> list[tuple[int, str, str]]:
    total_pages = _detect_eurogirls_total_pages(BeautifulSoup(first_html, "html.parser"))
    print(f"site=eurogirls pages={total_pages}", flush=True)
    page_htmls = [(1, first_url, first_html)]
    missing_pages: list[int] = []
    for page_num in range(2, total_pages + 1):
        page_url = _eurogirls_page_url(first_url, page_num)
        loaded = False
        for attempt in range(1, 4):
            try:
                page.goto(page_url, wait_until=wait_until, timeout=timeout_ms)
                page.wait_for_timeout(int(max(2.0, wait_sec / 2.0) * 1000))
                page_html = page.content()
                page_title = BeautifulSoup(page_html, "html.parser").title
                page_title_text = page_title.get_text(" ", strip=True) if page_title else ""
                if "Just a moment" in page_title_text or "/escort/" not in page_html:
                    raise RuntimeError("challenge/not loaded")
                page_htmls.append((page_num, page.url, page_html))
                print(f"site=eurogirls page={page_num}/{total_pages} loaded", flush=True)
                loaded = True
                break
            except Exception as exc:
                print(
                    f"site=eurogirls page={page_num}/{total_pages} attempt={attempt}/3 failed: {exc}",
                    flush=True,
                )
        if not loaded:
            missing_pages.append(page_num)
    if missing_pages:
        raise RuntimeError(
            "Eurogirls pagination incomplete; missing pages: "
            + ", ".join(str(page_num) for page_num in missing_pages)
        )
    return page_htmls


def scrape_eurogirls(url: str, chrome_path: Path, wait_sec: float) -> list[MultiListing]:
    browser_paths = _browser_candidates(chrome_path)
    if not browser_paths:
        print("site=eurogirls skipped: Chrome/Edge executable not found.")
        return []
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        print(f"site=eurogirls skipped: playwright is not installed ({exc})")
        return []

    page_htmls: list[tuple[int, str, str]] = []
    last_error = ""
    profile_root = ensure_dir(default_data_root() / "browser_profiles" / "eurogirls")
    with sync_playwright() as playwright:
        for browser_path in browser_paths:
            profile_dir = ensure_dir(profile_root / _safe_filename(browser_path.stem, max_len=32))
            for attempt in range(1, 4):
                context = None
                try:
                    print(f"site=eurogirls browser={browser_path.name} attempt={attempt}/3", flush=True)
                    context = playwright.chromium.launch_persistent_context(
                        user_data_dir=str(profile_dir),
                        executable_path=str(browser_path),
                        headless=False,
                        viewport={"width": 1400, "height": 1000},
                        user_agent=(
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                            "(KHTML, like Gecko) Chrome/126 Safari/537.36"
                        ),
                        args=[
                            "--disable-blink-features=AutomationControlled",
                            "--disable-dev-shm-usage",
                            "--no-first-run",
                            "--no-default-browser-check",
                        ],
                    )
                    page = context.pages[0] if context.pages else context.new_page()
                    page.goto(url, wait_until="commit", timeout=45000)
                    page.wait_for_timeout(int(max(wait_sec, 8.0) * attempt * 1000))
                    html_text = page.content()
                    first_url = page.url
                    title = BeautifulSoup(html_text, "html.parser").title
                    title_text = title.get_text(" ", strip=True) if title else ""
                    if "Just a moment" not in title_text and "/escort/" in html_text:
                        page_htmls = _load_all_eurogirls_pages(
                            page,
                            first_url,
                            html_text,
                            wait_sec,
                            "commit",
                            45000,
                        )
                        break
                    last_error = f"Cloudflare page did not clear; title={title_text!r}"
                except Exception as exc:
                    last_error = str(exc)
                finally:
                    if context is not None:
                        try:
                            context.close()
                        except Exception:
                            pass
                if page_htmls:
                    break
            if page_htmls:
                break

    if not page_htmls:
        try:
            with sync_playwright() as playwright:
                for browser_path in browser_paths:
                    browser = None
                    try:
                        print(f"site=eurogirls fallback_browser={browser_path.name}", flush=True)
                        browser = playwright.chromium.launch(
                            executable_path=str(browser_path),
                            headless=False,
                            args=[
                                "--disable-blink-features=AutomationControlled",
                                "--disable-dev-shm-usage",
                                "--no-first-run",
                                "--no-default-browser-check",
                            ],
                        )
                        page = browser.new_page(
                            viewport={"width": 1400, "height": 1000},
                            user_agent=(
                                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                "(KHTML, like Gecko) Chrome/126 Safari/537.36"
                            ),
                        )
                        page.goto(url, wait_until="domcontentloaded", timeout=90000)
                        page.wait_for_timeout(int(max(wait_sec, 8.0) * 1000))
                        html_text = page.content()
                        first_url = page.url
                        title = BeautifulSoup(html_text, "html.parser").title
                        title_text = title.get_text(" ", strip=True) if title else ""
                        if "Just a moment" in title_text or "/escort/" not in html_text:
                            last_error = f"fallback Cloudflare page did not clear; title={title_text!r}"
                            continue
                        page_htmls = _load_all_eurogirls_pages(
                            page,
                            first_url,
                            html_text,
                            wait_sec,
                            "domcontentloaded",
                            90000,
                        )
                        break
                    except Exception as exc:
                        last_error = str(exc)
                    finally:
                        if browser is not None:
                            try:
                                browser.close()
                            except Exception:
                                pass
                    if page_htmls:
                        break
        except Exception as exc:
            last_error = str(exc)

    if not page_htmls:
        print(f"site=eurogirls skipped: browser fetch failed after retries ({last_error})")
        return []

    listings: list[MultiListing] = []
    for page_num, page_url, html_text in page_htmls:
        page_listings = _parse_eurogirls_page(html_text, page_url, page_num)
        print(f"site=eurogirls page={page_num} listings={len(page_listings)}", flush=True)
        listings.extend(page_listings)
    print(f"site=eurogirls listings={len(listings)}", flush=True)
    return listings


def _clean_eurogirls_name(value: str) -> str:
    value = _clean_text(value, max_len=160)
    markers = [
        " Independent ",
        " Verified ",
        " Review ",
        " Video ",
        " Escorts ",
        " Tour ",
        " NEW ",
    ]
    end = len(value)
    for marker in markers:
        index = value.find(marker)
        if index > 0:
            end = min(end, index)
    return value[:end].strip() or value


def _parse_markt_page(html_text: str, page_url: str, page_num: int) -> list[MultiListing]:
    soup = BeautifulSoup(html_text, "html.parser")
    listings: list[MultiListing] = []
    for card in soup.select("div.clsy-c-carousel__item"):
        image = card.select_one('img[src*="imagecache.markt.de"]')
        if image is None:
            continue
        image_url = image.get("src") or ""
        if not image_url:
            continue
        title = _clean_markt_title(card.get_text(" ", strip=True) or image.get("alt") or "")
        if _has_excluded_ts_marker(title):
            continue
        listings.append(
            MultiListing(
                site="markt",
                page=page_num,
                display_name=title,
                image_url=urljoin(page_url, image_url),
                profile_url="",
                source_page_url=page_url,
            )
        )
    return listings


def _markt_next_url(html_text: str, page_url: str) -> str | None:
    soup = BeautifulSoup(html_text, "html.parser")
    for link in soup.find_all("link", rel=True, href=True):
        if "next" in link.get("rel", []):
            return urljoin(page_url, link["href"])
    return None


def _markt_first_page_url(url: str) -> str:
    return _url_with_query_value(url, "page", 1)


def scrape_markt(session: requests.Session, url: str) -> list[MultiListing]:
    session.cookies.set("MARKT_AGE_CONFIRM", "true", domain=".markt.de")
    listings: list[MultiListing] = []
    current_url = _markt_first_page_url(url)
    seen_urls: set[str] = set()
    page_num = 1
    while current_url and current_url not in seen_urls and page_num <= 80:
        seen_urls.add(current_url)
        response = session.get(current_url, timeout=40)
        response.raise_for_status()
        page_listings = _parse_markt_page(response.text, current_url, page_num)
        print(f"site=markt page={page_num} listings={len(page_listings)}")
        listings.extend(page_listings)
        current_url = _markt_next_url(response.text, current_url)
        page_num += 1
        if current_url and current_url in seen_urls:
            break
    print(f"site=markt listings={len(listings)}")
    return listings


def _clean_markt_title(value: str) -> str:
    value = _clean_text(value, max_len=220)
    match = re.search(r"\b\d{5}\s+[A-ZÄÖÜa-zäöüß-]+", value)
    if match and match.start() > 12:
        value = value[: match.start()].strip()
    return _clean_text(value, max_len=140)


def _is_usable_url_face(
    result,
    image: Image.Image,
    min_face_px: int,
    max_face_blockiness: float = 38.0,
    max_upper_face_blockiness: float = 36.0,
    min_face_blur_var: float = 10.0,
) -> tuple[bool, dict[str, float | bool]]:
    if result.detector == "haar":
        return False, {}
    if min(result.face_width_px, result.face_height_px) < min_face_px:
        return False, {}
    quality = _face_region_quality(image, result.bbox_xyxy)
    if quality["face_blockiness"] > max_face_blockiness:
        return False, {}
    if quality["upper_face_blockiness"] > max_upper_face_blockiness:
        return False, {}
    if quality["face_blur_var"] < min_face_blur_var:
        return False, {}
    crop_quality = _face_region_quality(result.crop, (0, 0, result.crop.width, result.crop.height))
    if crop_quality["upper_face_blockiness"] > max_upper_face_blockiness:
        return False, {}
    if crop_quality["face_blur_var"] < min_face_blur_var:
        return False, {}

    has_eye_features = _crop_has_eye_features(result.crop)
    if not has_eye_features:
        # Lightly relaxed mode: allow only high-confidence, large, sharp MediaPipe faces.
        if result.confidence < 0.82:
            return False, {}
        if min(result.face_width_px, result.face_height_px) < 90:
            return False, {}
        if crop_quality["face_blur_var"] < 80.0:
            return False, {}
        if crop_quality["upper_face_blockiness"] > 24.0:
            return False, {}

    return True, {
        "face_blockiness": quality["face_blockiness"],
        "upper_face_blockiness": quality["upper_face_blockiness"],
        "face_blur_var": quality["face_blur_var"],
        "crop_upper_face_blockiness": crop_quality["upper_face_blockiness"],
        "crop_face_blur_var": crop_quality["face_blur_var"],
        "has_eye_features": has_eye_features,
    }


def _write_gallery(output_dir: Path, rows: list[dict[str, object]]) -> Path:
    cards = []
    for row in rows:
        crop_href = _relative(Path(str(row["copied_crop_path"])), output_dir)
        source_href = _relative(Path(str(row["copied_source_path"])), output_dir)
        profile_url = str(row.get("profile_url", ""))
        name = str(row.get("display_name", ""))
        site = str(row.get("site", ""))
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
                <div class="rank">#{rank:03d} | {score:+.4f} | {html.escape(site)}</div>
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
  <title>Multi URL Face Ranking Demo</title>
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
  <header><h1>Multi URL Face Ranking Demo</h1><div class="sub">Top {len(rows)} images from supported listing URLs, ranked by the current personal face model.</div></header>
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
    output_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / "rankings" / f"multi_url_top_{args.top_n}_{timestamp}")
    output_dir = ensure_dir(output_dir)
    cache_dir = ensure_dir(args.cache_root / f"multi_url_{timestamp}")
    raw_dir = ensure_dir(cache_dir / "raw")
    temp_crop_dir = ensure_dir(cache_dir / "crops")

    session = _make_session()
    listings: list[MultiListing] = []
    listings.extend(scrape_ladies(session, DEFAULT_URLS["ladies"], args.delay_sec))
    listings.extend(scrape_rotelaterne(session, DEFAULT_URLS["rotelaterne"]))
    if not args.skip_eurogirls:
        listings.extend(scrape_eurogirls(DEFAULT_URLS["eurogirls"], args.chrome_path, args.browser_wait_sec))
    listings.extend(scrape_markt(session, DEFAULT_URLS["markt"]))

    unique: dict[tuple[str, str], MultiListing] = {}
    for item in listings:
        if _has_excluded_ts_marker(item.display_name):
            continue
        unique[(item.site, item.image_url)] = item
    listings = list(unique.values())
    print(f"total_unique_listings={len(listings)}")
    listing_counts = Counter(item.site for item in listings)
    if args.require_all_sites:
        required_sites = set(DEFAULT_URLS)
        if args.skip_eurogirls:
            required_sites.remove("eurogirls")
        missing_sites = sorted(required_sites.difference(listing_counts))
        if missing_sites:
            raise RuntimeError(
                "Ranking aborted because these configured sites returned no listings: "
                + ", ".join(missing_sites)
            )
    if not listings:
        raise RuntimeError("No listing cover images found.")

    downloaded: list[tuple[MultiListing, Path]] = []
    for index, item in enumerate(tqdm(listings, desc="download covers"), start=1):
        suffix = Path(urlparse(item.image_url).path).suffix or ".jpg"
        image_path = raw_dir / f"{index:05d}_{item.site}_{_safe_filename(item.display_name)}{suffix}"
        if _download_image(session, item.image_url, image_path, item.profile_url or item.source_page_url):
            downloaded.append((item, image_path))
    print(f"downloaded={len(downloaded)}")
    downloaded_counts = Counter(item.site for item, _ in downloaded)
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
        min_blur_var=10.0,
        max_blockiness=38.0,
    )

    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for item, image_path in tqdm(downloaded, desc="detect and score"):
            image = Image.open(image_path).convert("RGB")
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

            crop_path = temp_crop_dir / f"{image_path.stem}.jpg"
            result.crop.save(crop_path, quality=95)
            tensor = transform(result.crop).unsqueeze(0).to(device)
            score = float(model(tensor).item())
            rows.append(
                {
                    "rank": 0,
                    "personal_score": score,
                    "site": item.site,
                    "display_name": item.display_name,
                    "page": item.page,
                    "profile_url": item.profile_url,
                    "source_page_url": item.source_page_url,
                    "image_url": item.image_url,
                    "raw_image_path": str(image_path),
                    "crop_path": str(crop_path),
                    "detector": result.detector,
                    "detector_confidence": result.confidence,
                    "face_width_px": result.face_width_px,
                    "face_height_px": result.face_height_px,
                    **quality,
                }
            )

    if not rows:
        raise RuntimeError("No usable faces were detected in downloaded cover images.")

    rows.sort(key=lambda row: float(row["personal_score"]), reverse=True)
    usable_counts = Counter(str(row["site"]) for row in rows)
    rows = rows[: args.top_n]
    top_counts = Counter(str(row["site"]) for row in rows)
    crop_output_dir = ensure_dir(output_dir / "crops")
    source_output_dir = ensure_dir(output_dir / "sources")
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        score = float(row["personal_score"])
        site = _safe_filename(str(row["site"]), max_len=24)
        name = _safe_filename(str(row["display_name"]))
        crop_src = Path(str(row["crop_path"]))
        raw_src = Path(str(row["raw_image_path"]))
        crop_dst = crop_output_dir / f"{rank:03d}_{score:+.4f}_{site}_{name}.jpg"
        raw_dst = source_output_dir / f"{rank:03d}_{score:+.4f}_{site}_{name}{raw_src.suffix.lower() or '.jpg'}"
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
    summary_path = output_dir / "summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                f"checkpoint={checkpoint_path}",
                f"total_unique_listings={sum(listing_counts.values())}",
                f"downloaded={sum(downloaded_counts.values())}",
                f"usable_faces_total={sum(usable_counts.values())}",
                f"top_n_requested={args.top_n}",
                f"top_n_output={len(rows)}",
                "",
                "[listings_by_site]",
                *[f"{site}={count}" for site, count in sorted(listing_counts.items())],
                "",
                "[downloaded_by_site]",
                *[f"{site}={count}" for site, count in sorted(downloaded_counts.items())],
                "",
                "[usable_faces_by_site]",
                *[f"{site}={count}" for site, count in sorted(usable_counts.items())],
                "",
                "[top_output_by_site]",
                *[f"{site}={count}" for site, count in sorted(top_counts.items())],
                "",
            ]
        ),
        encoding="utf-8",
    )

    if not args.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)

    print(f"checkpoint={checkpoint_path}")
    print(f"usable_faces_total={sum(usable_counts.values())}")
    print("usable_faces_by_site=" + ", ".join(f"{site}:{count}" for site, count in sorted(usable_counts.items())))
    print(f"usable_ranked={len(rows)}")
    print("top_output_by_site=" + ", ".join(f"{site}:{count}" for site, count in sorted(top_counts.items())))
    print(f"output_dir={output_dir}")
    print(f"ranking_csv={csv_path}")
    print(f"summary={summary_path}")
    print(f"html_gallery={html_path}")


if __name__ == "__main__":
    main()
