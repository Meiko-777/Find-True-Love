from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.plp.config import DEFAULT_OUTPUT_ROOT, ensure_dir
from src.plp.models.face_regressor import FaceRegressor
from src.plp.train.face_dataset import build_transforms


class PairwisePreferenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        left_path = Path(row["left_crop_path"])
        right_path = Path(row["right_crop_path"])
        left = Image.open(left_path).convert("RGB")
        right = Image.open(right_path).convert("RGB")
        if self.transform is not None:
            left = self.transform(left)
            right = self.transform(right)
        target = 1.0 if str(row["winner_side"]).lower() == "left" else 0.0
        return left, right, torch.tensor(target, dtype=torch.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune the face model from personal A/D preferences.")
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "face_regressor_female" / "best.pt",
    )
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "face_regressor_personal",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Default trains only the head to avoid overfitting small personal preference sets.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_comparisons(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"left_crop_path", "right_crop_path", "winner_side"}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"comparisons.csv missing columns: {sorted(missing)}")
    frame = frame[frame["winner_side"].astype(str).str.lower().isin({"left", "right"})].copy()
    frame = frame[
        frame["left_crop_path"].map(lambda p: Path(str(p)).exists())
        & frame["right_crop_path"].map(lambda p: Path(str(p)).exists())
    ].copy()
    if len(frame) < 10:
        raise RuntimeError(f"Need at least 10 valid A/D comparisons; got {len(frame)}")
    return frame


def _pairwise_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for left, right, target in loader:
            left = left.to(device, non_blocking=True)
            right = right.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = model(left) - model(right)
            pred = (logits > 0).float()
            correct += int((pred == target).sum().item())
            total += int(target.numel())
    return float(correct / max(1, total))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)

    checkpoint = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    backbone = checkpoint["args"]["backbone"]
    model = FaceRegressor(backbone, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])

    if not args.unfreeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False

    frame = _load_comparisons(args.comparisons)
    transform = build_transforms(train=True)
    dataset = PairwisePreferenceDataset(frame, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    eval_dataset = PairwisePreferenceDataset(frame, build_transforms(train=False))
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    history: list[dict[str, float | int]] = []
    best_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        progress = tqdm(loader, desc=f"personal epoch {epoch}/{args.epochs}")
        for left, right, target in progress:
            left = left.to(device, non_blocking=True)
            right = right.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(left) - model(right)
                loss = loss_fn(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
            progress.set_postfix(loss=f"{np.mean(losses):.4f}")

        accuracy = _pairwise_accuracy(model, eval_loader, device)
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "pairwise_accuracy": accuracy}
        history.append(record)
        print(json.dumps(record, ensure_ascii=True))

        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": {
                        "backbone": backbone,
                        "base_checkpoint": str(args.base_checkpoint),
                        "comparisons": str(args.comparisons),
                        "unfreeze_backbone": args.unfreeze_backbone,
                    },
                    "personal_preference": True,
                    "num_comparisons": int(len(frame)),
                    "best_pairwise_accuracy": best_accuracy,
                },
                output_dir / "best.pt",
            )

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best_checkpoint={output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
