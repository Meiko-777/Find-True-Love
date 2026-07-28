from __future__ import annotations

import argparse
import csv
import html
import shutil
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from src.plp.config import DEFAULT_OUTPUT_ROOT
from src.plp.models.face_regressor import FaceRegressor
from src.plp.train.face_dataset import IMAGENET_MEAN, IMAGENET_STD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank prepared personal face crops with a preference model.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "face_regressor_personal" / "best.pt",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--copy-dir", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--include-low-quality", action="store_true")
    return parser.parse_args()


def _load_rank_frame(manifest_path: Path, include_low_quality: bool) -> pd.DataFrame:
    frame = pd.read_csv(manifest_path)
    if "crop_path" not in frame.columns:
        raise RuntimeError("manifest.csv must contain crop_path")
    frame = frame[frame["crop_path"].notna() & (frame["crop_path"].astype(str).str.len() > 0)].copy()
    if "train_eligible" in frame.columns and not include_low_quality:
        frame = frame[frame["train_eligible"].astype(str).str.lower().isin({"true", "1", "yes"})].copy()
    elif "status" in frame.columns and not include_low_quality:
        frame = frame[frame["status"].astype(str).str.lower() == "usable"].copy()
    frame = frame[frame["crop_path"].map(lambda p: Path(str(p)).exists())].copy()
    if frame.empty:
        raise RuntimeError("No usable crop_path rows to rank.")
    return frame.reset_index(drop=True)


def _safe_copy_name(rank: int, score: float, path: Path) -> str:
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in path.stem)[:80]
    return f"{rank:03d}_{score:+.4f}_{safe_stem}{path.suffix.lower() or '.jpg'}"


def _relative_href(path: Path, base_dir: Path) -> str:
    return path.relative_to(base_dir).as_posix()


def _write_html_gallery(copy_dir: Path, rows: list[dict[str, str | int | float]]) -> Path:
    html_path = copy_dir / "index.html"
    cards: list[str] = []
    for row in rows:
        rank = int(row["rank"])
        score = float(row["personal_score"])
        crop_value = str(row.get("copied_crop_path", ""))
        source_value = str(row.get("copied_source_path", ""))
        title = f"#{rank:03d}  score={score:+.4f}"
        crop_href = _relative_href(Path(crop_value), copy_dir) if crop_value else ""
        source_href = _relative_href(Path(source_value), copy_dir) if source_value else ""
        source_link = (
            f'<a class="source" href="{html.escape(source_href)}" target="_blank">open source</a>'
            if source_href
            else '<span class="missing">source not copied</span>'
        )
        cards.append(
            f"""
            <article class="card">
              <a href="{html.escape(crop_href)}" target="_blank">
                <img src="{html.escape(crop_href)}" alt="{html.escape(title)}">
              </a>
              <div class="meta">
                <div class="rank">{html.escape(title)}</div>
                <div class="name">{html.escape(Path(crop_value).name if crop_value else '')}</div>
                {source_link}
              </div>
            </article>
            """
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Face Ranking Gallery</title>
  <style>
    body {{
      margin: 0;
      background: #111;
      color: #eee;
      font-family: "Segoe UI", Arial, sans-serif;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      padding: 14px 20px;
      background: rgba(17, 17, 17, 0.94);
      border-bottom: 1px solid #333;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      font-weight: 600;
    }}
    .sub {{
      margin-top: 4px;
      color: #aaa;
      font-size: 13px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
      gap: 16px;
      padding: 18px;
    }}
    .card {{
      background: #1b1b1b;
      border: 1px solid #333;
      border-radius: 10px;
      overflow: hidden;
      box-shadow: 0 8px 20px rgba(0,0,0,0.25);
    }}
    img {{
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      display: block;
      background: #222;
    }}
    .meta {{
      padding: 10px 12px 12px;
    }}
    .rank {{
      font-size: 15px;
      font-weight: 700;
      color: #fff;
    }}
    .name {{
      margin: 6px 0;
      color: #aaa;
      font-size: 12px;
      overflow-wrap: anywhere;
    }}
    a {{
      color: #7db8ff;
      text-decoration: none;
    }}
    a:hover {{
      text-decoration: underline;
    }}
    .missing {{
      color: #777;
      font-size: 12px;
    }}
  </style>
</head>
<body>
  <header>
    <h1>Face Ranking Gallery</h1>
    <div class="sub">Top {len(rows)} results. Click an image to open the crop; click "open source" for the original/source image if available.</div>
  </header>
  <main class="grid">
    {''.join(cards)}
  </main>
</body>
</html>
"""
    html_path.write_text(document, encoding="utf-8")
    return html_path


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    backbone = checkpoint["args"]["backbone"]
    model = FaceRegressor(backbone, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    frame = _load_rank_frame(args.manifest, args.include_low_quality)

    rows: list[dict[str, str | int | float]] = []
    with torch.no_grad():
        for _, row in tqdm(frame.iterrows(), total=len(frame), desc="rank faces"):
            crop_path = Path(str(row["crop_path"]))
            image = Image.open(crop_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            score = float(model(tensor).item())
            rows.append(
                {
                    "rank": 0,
                    "personal_score": score,
                    "crop_path": str(crop_path.resolve()),
                    "source_path": str(row.get("source_path", "")),
                    "status": str(row.get("status", "")),
                    "face_width_px": str(row.get("face_width_px", "")),
                    "face_height_px": str(row.get("face_height_px", "")),
                }
            )

    rows.sort(key=lambda item: float(item["personal_score"]), reverse=True)
    rows = rows[: args.top_n]
    for index, row in enumerate(rows, start=1):
        row["rank"] = index

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.copy_dir is not None:
        crop_dir = args.copy_dir / "crops"
        source_dir = args.copy_dir / "sources"
        crop_dir.mkdir(parents=True, exist_ok=True)
        source_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            rank = int(row["rank"])
            score = float(row["personal_score"])
            crop_path = Path(str(row["crop_path"]))
            copied_crop = crop_dir / _safe_copy_name(rank, score, crop_path)
            shutil.copy2(crop_path, copied_crop)
            row["copied_crop_path"] = str(copied_crop)
            source_value = str(row.get("source_path", ""))
            if source_value:
                source_path = Path(source_value)
                if source_path.exists():
                    copied_source = source_dir / _safe_copy_name(rank, score, source_path)
                    shutil.copy2(source_path, copied_source)
                    row["copied_source_path"] = str(copied_source)
        gallery_path = _write_html_gallery(args.copy_dir, rows)

    print(f"wrote={args.output_csv} rows={len(rows)}")
    if args.copy_dir is not None:
        print(f"copied_top={args.copy_dir}")
        print(f"html_gallery={gallery_path}")


if __name__ == "__main__":
    main()
