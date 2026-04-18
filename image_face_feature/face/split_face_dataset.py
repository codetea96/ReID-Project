#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Split images under data/face/all/<class>/ into train/valid/test with a fixed seed.

Default split is 8/1/1 per class (stratified).

Example:
  python3 face/split_face_dataset.py --clear
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMG_EXTS


def _iter_images(dir_path: Path) -> list[Path]:
    return sorted([p for p in dir_path.iterdir() if _is_image(p)])


def _any_files_under(dir_path: Path) -> bool:
    if not dir_path.exists():
        return False
    for p in dir_path.rglob("*"):
        if p.is_file():
            return True
    return False


def _clear_dir(dir_path: Path) -> None:
    if dir_path.exists():
        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Split face database/all into train/valid/test (copy mode).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=repo_root / "data" / "face",
        help="Path to data/face (default: <repo_root>/data/face).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train ratio (default: 0.8).")
    parser.add_argument("--valid-ratio", type=float, default=0.1, help="Valid ratio (default: 0.1).")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio (default: 0.1).")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing train/valid/test directories before splitting.",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    all_dir = data_dir / "all"
    train_dir = data_dir / "train"
    valid_dir = data_dir / "valid"
    test_dir = data_dir / "test"

    if not all_dir.exists():
        raise FileNotFoundError(f"Missing input directory: {all_dir}")

    ratios_sum = args.train_ratio + args.valid_ratio + args.test_ratio
    if abs(ratios_sum - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {ratios_sum}")

    if args.clear:
        _clear_dir(train_dir)
        _clear_dir(valid_dir)
        _clear_dir(test_dir)
    else:
        # Consider output "non-empty" only if it already contains files (not just empty folders).
        non_empty = [d for d in (train_dir, valid_dir, test_dir) if _any_files_under(d)]
        if non_empty:
            raise RuntimeError(
                "Output directories are not empty: "
                + ", ".join(str(d) for d in non_empty)
                + ". Re-run with --clear to overwrite."
            )
        train_dir.mkdir(parents=True, exist_ok=True)
        valid_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([p for p in all_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No class subdirectories found under: {all_dir}")

    rng = random.Random(args.seed)
    totals = {"train": 0, "valid": 0, "test": 0}

    for class_dir in class_dirs:
        class_name = class_dir.name
        images = _iter_images(class_dir)
        if not images:
            raise RuntimeError(f"No images found in: {class_dir}")

        rng.shuffle(images)
        n_total = len(images)
        n_train = int(n_total * args.train_ratio)
        n_valid = int(n_total * args.valid_ratio)
        n_test = n_total - n_train - n_valid

        split_train = images[:n_train]
        split_valid = images[n_train : n_train + n_valid]
        split_test = images[n_train + n_valid :]

        out_train = train_dir / class_name
        out_valid = valid_dir / class_name
        out_test = test_dir / class_name
        out_train.mkdir(parents=True, exist_ok=True)
        out_valid.mkdir(parents=True, exist_ok=True)
        out_test.mkdir(parents=True, exist_ok=True)

        for src in split_train:
            shutil.copy2(src, out_train / src.name)
        for src in split_valid:
            shutil.copy2(src, out_valid / src.name)
        for src in split_test:
            shutil.copy2(src, out_test / src.name)

        print(
            f"[{class_name}] total={n_total} -> train={len(split_train)} valid={len(split_valid)} test={len(split_test)}"
        )
        totals["train"] += len(split_train)
        totals["valid"] += len(split_valid)
        totals["test"] += len(split_test)

    print(f"Total: train={totals['train']} valid={totals['valid']} test={totals['test']}")
    print(f"Input kept at: {all_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
