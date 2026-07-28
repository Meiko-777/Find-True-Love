from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.plp.config import DEFAULT_OUTPUT_ROOT, ensure_dir
from src.plp.models.face_regressor import FaceRegressor
from src.plp.train.face_dataset import FaceScoreDataset, build_transforms
from src.plp.train.metrics import pearsonr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train face score regressor.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "face_regressor")
    parser.add_argument("--backbone", type=str, default="tf_efficientnet_b0.ns_jft_in1k")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_backbone_trainable(model: FaceRegressor, trainable: bool) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = trainable


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, loss_fn: nn.Module) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    preds: list[float] = []
    targets: list[float] = []
    for images, scores in loader:
        images = images.to(device, non_blocking=True)
        scores = scores.to(device, non_blocking=True)
        output = model(images)
        loss = loss_fn(output, scores)
        losses.append(float(loss.item()))
        preds.extend(output.detach().cpu().numpy().tolist())
        targets.extend(scores.detach().cpu().numpy().tolist())
    pred_arr = np.asarray(preds)
    target_arr = np.asarray(targets)
    return {
        "loss": float(np.mean(losses)),
        "mae": float(np.mean(np.abs(pred_arr - target_arr))),
        "pearson": pearsonr(pred_arr, target_arr),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)

    frame = pd.read_csv(args.manifest)
    if len(frame) < 50:
        raise RuntimeError(f"Need at least 50 prepared faces; got {len(frame)}")
    train_frame, val_frame = train_test_split(frame, test_size=args.val_size, random_state=args.seed)
    score_min = float(train_frame["score"].min())
    score_max = float(train_frame["score"].max())

    train_ds = FaceScoreDataset(train_frame, build_transforms(train=True), score_min, score_max)
    val_ds = FaceScoreDataset(val_frame, build_transforms(train=False), score_min, score_max)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FaceRegressor(args.backbone, pretrained=not args.no_pretrained).to(device)
    loss_fn = nn.SmoothL1Loss(beta=0.08)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_pearson = -1.0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        set_backbone_trainable(model, epoch > args.freeze_backbone_epochs)
        model.train()
        train_losses: list[float] = []

        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for images, scores in progress:
            images = images.to(device, non_blocking=True)
            scores = scores.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                output = model(images)
                loss = loss_fn(output, scores)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))
            progress.set_postfix(loss=f"{np.mean(train_losses):.4f}")

        val_metrics = evaluate(model, val_loader, device, loss_fn)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            **val_metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=True))

        if val_metrics["pearson"] > best_pearson:
            best_pearson = val_metrics["pearson"]
            checkpoint = {
                "model_state": model.state_dict(),
                "args": vars(args),
                "score_min": score_min,
                "score_max": score_max,
                "best_pearson": best_pearson,
            }
            torch.save(checkpoint, output_dir / "best.pt")

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best_checkpoint={output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
