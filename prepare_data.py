"""Validate the raw rice dataset and build a small, canonical image cache.

The raw folders use inconsistent class spellings between splits
("Leaf scald" / "Leaf Scald", "rice" / "Rice"). This script normalizes class
names and resizes the very large source images once, so training does not have
to decode 4000x4000 JPEGs every epoch.
"""

import argparse
import csv
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm


SPLITS = ("train", "val")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def normalize_key(name):
    """'Leaf_scald' / 'Leaf Scald' -> 'leaf scald'."""
    text = re.sub(r"[\W_]+", " ", name.strip().lower())
    return " ".join(text.split())


def canonical_name(key):
    return " ".join(part[:1].upper() + part[1:] for part in key.split())


def list_class_dirs(split_dir):
    result = []
    for path in sorted(split_dir.iterdir()):
        if path.is_dir() and not path.name.startswith("."):
            result.append(path)
    return result


def inspect_split(source, split):
    split_dir = source / split
    if not split_dir.is_dir():
        raise FileNotFoundError("Missing split directory: {}".format(split_dir))

    mapping = {}
    raw_dirs = {}
    for class_dir in list_class_dirs(split_dir):
        key = normalize_key(class_dir.name)
        if not key:
            raise ValueError("Cannot normalize class folder name: {}".format(class_dir))
        if key in mapping:
            raise ValueError(
                "Class folders collide after normalization in {}: {!r} and {!r}".format(
                    split_dir, mapping[key].name, class_dir.name
                )
            )
        mapping[key] = class_dir
        raw_dirs[class_dir.name] = class_dir
    if not mapping:
        raise ValueError("No class folders found in {}".format(split_dir))
    return mapping


def validate_images(source):
    """Count readable image files and skip unrelated files."""
    found = {}
    skipped = 0
    for split in SPLITS:
        for class_dir in list_class_dirs(source / split):
            images = []
            for path in sorted(class_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    images.append(path)
                elif path.is_file():
                    skipped += 1
            if not images:
                raise ValueError("No images found in {}".format(class_dir))
            found[(split, class_dir.name)] = images
    return found, skipped


def open_rgb(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
        return image


def resize_to_cache(source, destination, size, quality):
    source = Path(source)
    destination = Path(destination)
    image = open_rgb(source)
    # Keep the full leaf/panicle, preserving its aspect ratio, on a white canvas.
    image = ImageOps.pad(
        image,
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=(255, 255, 255),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(
        destination,
        format="JPEG",
        quality=quality,
        subsampling=0,
        optimize=False,
    )


def _convert_task(task):
    source, destination, size, quality = task
    resize_to_cache(source, destination, size, quality)
    return str(destination)


def backup_existing(output):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = output.with_name("{}.backup-{}".format(output.name, stamp))
    counter = 1
    while backup.exists():
        backup = output.with_name(
            "{}.backup-{}-{}".format(output.name, stamp, counter)
        )
        counter += 1
    output.rename(backup)
    return backup


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate and resize the rice disease dataset."
    )
    parser.add_argument(
        "--source",
        default="rice_dataset",
        help="raw dataset root containing train/ and val/ (default: rice_dataset)",
    )
    parser.add_argument(
        "--out",
        default="data/processed",
        help="output directory (default: data/processed)",
    )
    parser.add_argument(
        "--size", type=int, default=256, help="cached square image size (default: 256)"
    )
    parser.add_argument(
        "--quality", type=int, default=92, help="cached JPEG quality (default: 92)"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="parallel CPU workers (default: 4)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rename an existing output directory to a timestamped backup first",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.source).resolve()
    output = Path(args.out).resolve()

    if not source.is_dir():
        raise SystemExit("Source directory not found: {}".format(source))
    if not 64 <= args.size <= 1024:
        raise SystemExit("--size must be between 64 and 1024")
    if not 1 <= args.quality <= 100:
        raise SystemExit("--quality must be between 1 and 100")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if output == source or output in source.parents or source in output.parents:
        raise SystemExit("Output must be separate from the raw dataset directory.")

    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                "Output already exists and is not empty: {}\n"
                "Choose another --out or pass --overwrite "
                "(the old output is renamed, not deleted).".format(output)
            )
        backup = backup_existing(output)
        print("Existing output moved to: {}".format(backup))

    train_keys = inspect_split(source, "train")
    val_keys = inspect_split(source, "val")

    missing_in_val = sorted(set(train_keys) - set(val_keys))
    unexpected_in_val = sorted(set(val_keys) - set(train_keys))
    if missing_in_val or unexpected_in_val:
        raise SystemExit(
            "Class mismatch after normalization. Missing in val: {}; "
            "not present in train: {}".format(missing_in_val, unexpected_in_val)
        )

    class_keys = sorted(train_keys)
    class_names = [canonical_name(key) for key in class_keys]
    key_to_class = dict(zip(class_keys, class_names))

    raw_files, skipped_files = validate_images(source)
    source_to_class = {"train": {}, "val": {}}
    counts = {"train": [], "val": []}

    tasks = []
    manifest_rows = []
    for split in SPLITS:
        for class_key in class_keys:
            class_dir = train_keys[class_key] if split == "train" else val_keys[class_key]
            class_name = key_to_class[class_key]
            source_to_class[split][class_dir.name] = class_name
            images = raw_files[(split, class_dir.name)]
            counts[split].append(
                {"class": class_name, "source_class": class_dir.name, "count": len(images)}
            )
            for index, image_path in enumerate(images):
                relative_out = "{}/{}/{:06d}.jpg".format(split, class_name, index)
                tasks.append(
                    (
                        str(image_path),
                        str(output / relative_out),
                        args.size,
                        args.quality,
                    )
                )
                manifest_rows.append(
                    {
                        "split": split,
                        "source_class": class_dir.name,
                        "class": class_name,
                        "source_file": image_path.relative_to(source).as_posix(),
                        "output_file": relative_out,
                    }
                )

    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for class_name in class_names:
            (output / split / class_name).mkdir(parents=True, exist_ok=True)

    print("Normalized classes ({}): {}".format(len(class_names), ", ".join(class_names)))
    print("Images: {} (train {} / val {}), ignored non-image files: {}".format(
        len(tasks),
        sum(item["count"] for item in counts["train"]),
        sum(item["count"] for item in counts["val"]),
        skipped_files,
    ))
    print(
        "Writing {}x{} JPEG cache to {} ...".format(args.size, args.size, output)
    )

    started = time.perf_counter()
    try:
        if args.workers == 1:
            iterator = (_convert_task(task) for task in tasks)
            for _ in tqdm(iterator, total=len(tasks), desc="prepare", unit="img"):
                pass
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                iterator = pool.map(_convert_task, tasks, chunksize=8)
                for _ in tqdm(iterator, total=len(tasks), desc="prepare", unit="img"):
                    pass
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted. The partial cache was kept; rerun with "
                         "--overwrite to move it aside and rebuild.")

    actual_outputs = [output / row["output_file"] for row in manifest_rows]
    missing_outputs = [str(path) for path in actual_outputs if not path.is_file()]
    if missing_outputs:
        raise SystemExit("Conversion finished but files are missing: {}".format(
            missing_outputs[:5]
        ))

    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "source_class", "class", "source_file", "output_file"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(source),
        "cache_size": args.size,
        "pad_color": [255, 255, 255],
        "jpeg_quality": args.quality,
        "class_names": class_names,
        "num_classes": len(class_names),
        "counts": counts,
        "source_to_class": source_to_class,
        "num_images": len(tasks),
        "skipped_non_image_files": skipped_files,
    }
    with (output / "classes.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - started
    for split in SPLITS:
        detail = ", ".join(
            "{}={}".format(item["class"], item["count"]) for item in counts[split]
        )
        print("{} ({}): {}".format(split, sum(x["count"] for x in counts[split]), detail))
    print("Class mapping:")
    for split in SPLITS:
        for original, canonical in source_to_class[split].items():
            print("  {}/{} -> {}".format(split, original, canonical))
    print("Done in {:.1f}s. Cache: {}".format(elapsed, output))
    print("Metadata: {}".format(output / "classes.json"))
    print("Manifest: {}".format(output / "manifest.csv"))


if __name__ == "__main__":
    main()
