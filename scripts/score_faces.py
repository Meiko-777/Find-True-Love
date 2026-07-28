from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.plp.models.face_regressor import FaceRegressor
from src.plp.train.face_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.plp.vision.face_preprocess import FacePreprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score images with a trained face regressor.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = FaceRegressor(checkpoint["args"]["backbone"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    preprocessor = FacePreprocessor(output_size=224)
    score_min = float(checkpoint["score_min"])
    score_max = float(checkpoint["score_max"])

    image_paths = [
        p for p in args.input_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    rows = []
    with torch.no_grad():
        for path in image_paths:
            result = preprocessor.process_path(path)
            if result is None:
                continue
            tensor = transform(result.crop).unsqueeze(0).to(device)
            normalized = float(model(tensor).item())
            normalized = max(0.0, min(1.0, normalized))
            score = score_min + normalized * (score_max - score_min)
            rows.append({"image_path": str(path.resolve()), "score": score, "normalized": normalized})

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "score", "normalized"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["score"], reverse=True))
    print(f"wrote={args.output_csv} rows={len(rows)}")


if __name__ == "__main__":
    main()
