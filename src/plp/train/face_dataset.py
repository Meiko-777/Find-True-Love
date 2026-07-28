from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(train: bool, image_size: int = 224):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.88, 1.0), ratio=(0.92, 1.08)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
                transforms.RandomRotation(degrees=6),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class FaceScoreDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None, score_min: float | None = None, score_max: float | None = None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.score_min = float(score_min if score_min is not None else self.frame["score"].min())
        self.score_max = float(score_max if score_max is not None else self.frame["score"].max())
        self.score_range = max(1e-6, self.score_max - self.score_min)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = Image.open(Path(row["crop_path"])).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        score = (float(row["score"]) - self.score_min) / self.score_range
        return image, torch.tensor(score, dtype=torch.float32)
