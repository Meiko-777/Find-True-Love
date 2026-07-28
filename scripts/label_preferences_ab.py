from __future__ import annotations

import argparse
import csv
import random
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

import pandas as pd
from PIL import Image, ImageOps, ImageTk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive A/D preference labeler for face crops.")
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        required=True,
        help="Can be provided multiple times to label across multiple prepared galleries/components.",
    )
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--component", type=str, default="face")
    parser.add_argument("--max-pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=420)
    return parser.parse_args()


def _load_crop_paths(manifest_path: Path, component: str) -> list[dict[str, str]]:
    frame = pd.read_csv(manifest_path)
    if "train_eligible" in frame.columns:
        eligible = frame[frame["train_eligible"].astype(str).str.lower().isin({"true", "1", "yes"})]
    elif "status" in frame.columns:
        eligible = frame[frame["status"].astype(str).str.lower() == "usable"]
    else:
        eligible = frame

    if "crop_path" not in eligible.columns:
        raise RuntimeError("manifest.csv must contain crop_path")
    paths = [str(Path(p)) for p in eligible["crop_path"].dropna().tolist() if str(p).strip()]
    paths = [p for p in paths if Path(p).exists()]
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 usable crop images; got {len(paths)}")
    return [
        {"crop_path": path, "component": component, "manifest": str(manifest_path.resolve())}
        for path in sorted(set(paths))
    ]


def _existing_pairs(comparisons_path: Path) -> set[tuple[str, str]]:
    if not comparisons_path.exists():
        return set()
    pairs: set[tuple[str, str]] = set()
    with comparisons_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            left = row.get("left_crop_path", "")
            right = row.get("right_crop_path", "")
            if left and right:
                pairs.add(tuple(sorted((left, right))))
    return pairs


def _append_comparison(
    comparisons_path: Path,
    left: dict[str, str],
    right: dict[str, str],
    winner_side: str,
) -> None:
    comparisons_path.parent.mkdir(parents=True, exist_ok=True)
    exists = comparisons_path.exists()
    winner = left if winner_side == "left" else right
    with comparisons_path.open("a", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "created_at",
            "preference_space",
            "left_component",
            "right_component",
            "left_crop_path",
            "right_crop_path",
            "winner_crop_path",
            "winner_side",
            "left_manifest",
            "right_manifest",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "preference_space": left["component"],
                "left_component": left["component"],
                "right_component": right["component"],
                "left_crop_path": left["crop_path"],
                "right_crop_path": right["crop_path"],
                "winner_crop_path": winner["crop_path"],
                "winner_side": winner_side,
                "left_manifest": left["manifest"],
                "right_manifest": right["manifest"],
            }
        )


def _load_display_image(path: str, size: int) -> ImageTk.PhotoImage:
    image = Image.open(path).convert("RGB")
    image = ImageOps.contain(image, (size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (24, 24, 24))
    offset = ((size - image.width) // 2, (size - image.height) // 2)
    canvas.paste(image, offset)
    return ImageTk.PhotoImage(canvas)


class PreferenceApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.rng = random.Random(args.seed)
        self.items: list[dict[str, str]] = []
        for manifest in args.manifest:
            self.items.extend(_load_crop_paths(manifest, args.component))
        if len(self.items) < 2:
            raise RuntimeError(f"Need at least 2 usable crop images; got {len(self.items)}")
        self.seen_pairs = _existing_pairs(args.comparisons)
        self.saved_count = len(self.seen_pairs)
        self.session_count = 0
        self.current_pair: tuple[dict[str, str], dict[str, str]] | None = None

        self.root = tk.Tk()
        self.root.title("A/D Face Preference Labeler")
        self.root.configure(bg="#181818")
        self.root.bind("a", lambda _event: self.choose("left"))
        self.root.bind("A", lambda _event: self.choose("left"))
        self.root.bind("d", lambda _event: self.choose("right"))
        self.root.bind("D", lambda _event: self.choose("right"))
        self.root.bind("s", lambda _event: self.skip())
        self.root.bind("S", lambda _event: self.skip())
        self.root.bind("q", lambda _event: self.root.destroy())
        self.root.bind("Q", lambda _event: self.root.destroy())
        self.root.bind("<Escape>", lambda _event: self.root.destroy())

        self.status = tk.Label(self.root, fg="#eeeeee", bg="#181818", font=("Segoe UI", 12))
        self.status.grid(row=0, column=0, columnspan=2, pady=(12, 8))

        self.left_img_label = tk.Label(self.root, bg="#181818")
        self.left_img_label.grid(row=1, column=0, padx=14, pady=8)
        self.right_img_label = tk.Label(self.root, bg="#181818")
        self.right_img_label.grid(row=1, column=1, padx=14, pady=8)

        self.left_button = tk.Button(self.root, text="A - Prefer Left", command=lambda: self.choose("left"), height=2)
        self.left_button.grid(row=2, column=0, sticky="ew", padx=14, pady=8)
        self.right_button = tk.Button(self.root, text="D - Prefer Right", command=lambda: self.choose("right"), height=2)
        self.right_button.grid(row=2, column=1, sticky="ew", padx=14, pady=8)

        self.skip_button = tk.Button(self.root, text="S - Skip", command=self.skip)
        self.skip_button.grid(row=3, column=0, sticky="ew", padx=14, pady=(4, 14))
        self.quit_button = tk.Button(self.root, text="Q / Esc - Quit", command=self.root.destroy)
        self.quit_button.grid(row=3, column=1, sticky="ew", padx=14, pady=(4, 14))

        self.left_photo: ImageTk.PhotoImage | None = None
        self.right_photo: ImageTk.PhotoImage | None = None
        self.next_pair()

    def run(self) -> None:
        self.root.mainloop()

    def _sample_pair(self) -> tuple[dict[str, str], dict[str, str]] | None:
        max_attempts = min(1000, len(self.items) * 5)
        for _ in range(max_attempts):
            left, right = self.rng.sample(self.items, 2)
            key = tuple(sorted((left["crop_path"], right["crop_path"])))
            if key not in self.seen_pairs:
                return left, right
        return None

    def next_pair(self) -> None:
        if self.session_count >= self.args.max_pairs:
            messagebox.showinfo("Done", f"Reached max-pairs={self.args.max_pairs}.")
            self.root.destroy()
            return
        pair = self._sample_pair()
        if pair is None:
            messagebox.showinfo("Done", "No more unseen random pairs found.")
            self.root.destroy()
            return
        self.current_pair = pair
        left, right = pair
        self.left_photo = _load_display_image(left["crop_path"], self.args.image_size)
        self.right_photo = _load_display_image(right["crop_path"], self.args.image_size)
        self.left_img_label.configure(image=self.left_photo)
        self.right_img_label.configure(image=self.right_photo)
        self.status.configure(
            text=(
                f"Session labels: {self.session_count} / {self.args.max_pairs}    "
                f"Total saved pairs: {self.saved_count}    "
                "Keys: A left, D right, S skip, Q quit"
            )
        )

    def choose(self, side: str) -> None:
        if self.current_pair is None:
            return
        left, right = self.current_pair
        _append_comparison(self.args.comparisons, left, right, side)
        self.seen_pairs.add(tuple(sorted((left["crop_path"], right["crop_path"]))))
        self.saved_count += 1
        self.session_count += 1
        self.next_pair()

    def skip(self) -> None:
        if self.current_pair is not None:
            left, right = self.current_pair
            self.seen_pairs.add(tuple(sorted((left["crop_path"], right["crop_path"]))))
        self.next_pair()


def main() -> None:
    args = parse_args()
    app = PreferenceApp(args)
    app.run()


if __name__ == "__main__":
    main()
