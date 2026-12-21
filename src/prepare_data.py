from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image

from utils import load_config


def find_raw_root(raw_dir: Path) -> Path:
    if (raw_dir / "train" / "A").is_dir():
        return raw_dir
    candidates = sorted(p.parent.parent for p in raw_dir.glob("*/train/A"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Could not find train/A, val/A and test/A under {raw_dir}. "
        "Check the dataset extraction path."
    )


def list_stems(folder: Path) -> dict[str, Path]:
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            files[path.stem] = path
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/siamese_unet.yaml")
    parser.add_argument("--raw", default=None, help="Override data.raw_dir")
    parser.add_argument("--out", default=None, help="Override data.processed_dir")
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--patches-per-image", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    raw_root = find_raw_root(Path(args.raw or data_cfg["raw_dir"]))
    out_root = Path(args.out or data_cfg["processed_dir"])
    patch_size = args.patch_size or int(data_cfg["patch_size"])
    patches_per_image = args.patches_per_image or int(data_cfg["patches_per_image"])
    seed = int(cfg["experiment"]["seed"])
    splits = list(data_cfg["splits"])

    out_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    summary = {}

    for split in splits:
        files_a = list_stems(raw_root / split / "A")
        files_b = list_stems(raw_root / split / "B")
        files_m = list_stems(raw_root / split / "label")

        if not files_a:
            raise FileNotFoundError(f"No images found in {raw_root / split / 'A'}")
        if not (files_a.keys() == files_b.keys() == files_m.keys()):
            raise ValueError(f"A/B/label filenames differ in split '{split}'")

        for sub in ("A", "B", "label"):
            (out_root / split / sub).mkdir(parents=True, exist_ok=True)

        split_count = 0
        for stem in sorted(files_a):
            image_a = Image.open(files_a[stem]).convert("RGB")
            image_b = Image.open(files_b[stem]).convert("RGB")
            mask = Image.open(files_m[stem]).convert("L")

            if not (image_a.size == image_b.size == mask.size):
                raise ValueError(f"Image/mask size mismatch for {stem}")
            width, height = image_a.size
            if width != 1024 or height != 1024:
                raise ValueError(f"Expected 1024x1024 LEVIR-CD image, got {image_a.size} for {stem}")

            tiles = [
                (x, y)
                for y in range(0, height, patch_size)
                for x in range(0, width, patch_size)
            ]
            if patches_per_image > len(tiles):
                raise ValueError("patches_per_image exceeds the number of tiles")

            rng = random.Random(f"{seed}:{split}:{stem}")
            selected = sorted(rng.sample(range(len(tiles)), patches_per_image))

            for tile_index in selected:
                x, y = tiles[tile_index]
                box = (x, y, x + patch_size, y + patch_size)
                name = f"{stem}_tile{tile_index:02d}.png"

                image_a.crop(box).save(out_root / split / "A" / name)
                image_b.crop(box).save(out_root / split / "B" / name)
                mask.crop(box).save(out_root / split / "label" / name)

                manifest_rows.append(
                    {
                        "split": split,
                        "filename": name,
                        "source": stem,
                        "tile": tile_index,
                        "x": x,
                        "y": y,
                    }
                )
                split_count += 1

        summary[split] = {
            "source_images": len(files_a),
            "patches": split_count,
        }
        print(f"{split}: {len(files_a)} images -> {split_count} patches")

    with open(out_root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "filename", "source", "tile", "x", "y"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary["total_patches"] = len(manifest_rows)
    summary["patch_size"] = patch_size
    summary["patches_per_image"] = patches_per_image
    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Total pairs: {len(manifest_rows)}")
    print(f"Manifest: {out_root / 'manifest.csv'}")


if __name__ == "__main__":
    main()
