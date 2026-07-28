from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a shuffled preference gallery from all website faces and a public-gallery sample."
    )
    parser.add_argument("--website-manifest", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path, required=True)
    parser.add_argument("--public-fraction", type=float, default=0.30)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _usable_rows(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "crop_path" not in frame.columns:
        raise RuntimeError(f"Manifest has no crop_path column: {path}")
    if "train_eligible" in frame.columns:
        frame = frame[frame["train_eligible"].astype(str).str.lower().isin({"true", "1", "yes"})]
    elif "status" in frame.columns:
        frame = frame[frame["status"].astype(str).str.lower() == "usable"]
    frame = frame[frame["crop_path"].map(lambda value: Path(str(value)).exists())].copy()
    return frame.drop_duplicates(subset=["crop_path"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.public_fraction <= 1.0:
        raise ValueError("--public-fraction must be between 0 and 1.")

    website = _usable_rows(args.website_manifest)
    public = _usable_rows(args.public_manifest)
    if len(website) < 2:
        raise RuntimeError(f"Need at least 2 website faces; got {len(website)}")
    if len(public) < 2:
        raise RuntimeError(f"Need at least 2 public-gallery faces; got {len(public)}")

    seed = args.seed or time.time_ns()
    sample_count = min(len(public), round(len(public) * args.public_fraction))
    public_sample = public.sample(n=sample_count, random_state=seed % (2**32))

    website = website.copy()
    public_sample = public_sample.copy()
    website["preference_source"] = "website"
    public_sample["preference_source"] = "public_gallery"

    columns = sorted(set(website.columns).union(public_sample.columns))
    mixed = pd.concat(
        [website.reindex(columns=columns), public_sample.reindex(columns=columns)],
        ignore_index=True,
    )
    mixed["train_eligible"] = True
    order = list(range(len(mixed)))
    random.Random(seed).shuffle(order)
    mixed = mixed.iloc[order].reset_index(drop=True)

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    mixed.to_csv(args.output_manifest, index=False, encoding="utf-8-sig")
    print(f"website_faces={len(website)}")
    print(f"public_faces_total={len(public)}")
    print(f"public_faces_sampled={len(public_sample)}")
    print(f"mixed_faces={len(mixed)}")
    print(f"seed={seed}")
    print(f"wrote_manifest={args.output_manifest}")


if __name__ == "__main__":
    main()
