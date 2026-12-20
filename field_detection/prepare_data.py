"""Convert the Hugging Face field rice pest/disease parquet files to YOLO format.

The source is already split into capture-session-level train/validation sets.
This script removes exact duplicate images, resolves train/validation overlap in
favour of training, and writes a clean YOLO dataset plus a manifest.
"""

import argparse
import csv
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


CLASS_NAMES = (
    "rice_leaf_roller",
    "rice_water_weevil",
    "rice_leafhopper",
    "bacterial_blight",
    "brown_spot",
    "rice_blast",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build a YOLO dataset from the field rice parquet files.")
    parser.add_argument("--source", default="data/field_hf/data", help="directory containing train-*.parquet")
    parser.add_argument("--out", default="data/field_yolo", help="output YOLO dataset directory")
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rename an existing output directory to a timestamped backup before rebuilding",
    )
    return parser.parse_args()


def md5_bytes(value):
    return hashlib.md5(value).hexdigest()


def to_rgb(image):
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def yolo_lines(bboxes, categories, width, height):
    lines = []
    clipped = 0
    skipped = 0
    for bbox, class_id in zip(bboxes, categories):
        if len(bbox) != 4:
            skipped += 1
            continue
        x, y, w, h = (float(value) for value in bbox)
        x1 = max(0.0, min(float(width), x))
        y1 = max(0.0, min(float(height), y))
        x2 = max(0.0, min(float(width), x + w))
        y2 = max(0.0, min(float(height), y + h))
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            skipped += 1
            continue
        if x1 != x or y1 != y or x2 != x + w or y2 != y + h:
            clipped += 1
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(int(class_id), cx, cy, bw, bh))
    return lines, clipped, skipped


def read_groups(files):
    groups = defaultdict(list)
    row_index = 0
    for parquet_path in files:
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(batch_size=512, columns=["image", "objects", "split"]):
            for row in batch.to_pylist():
                image = row.get("image") or {}
                raw = image.get("bytes")
                if not raw:
                    raise ValueError("Missing image bytes at row {}".format(row_index))
                objects = row.get("objects") or {}
                bboxes = objects.get("bbox") or []
                categories = objects.get("categories") or []
                if len(bboxes) != len(categories):
                    raise ValueError(
                        "bbox/category length mismatch at row {}: {} vs {}".format(
                            row_index, len(bboxes), len(categories)
                        )
                    )
                split = row.get("split")
                if split not in ("train", "validation"):
                    raise ValueError("Unexpected split {!r} at row {}".format(split, row_index))
                groups[md5_bytes(raw)].append(
                    {
                        "row_index": row_index,
                        "source_file": parquet_path.name,
                        "split": split,
                        "n_boxes": len(bboxes),
                        "label_set": tuple(sorted({int(value) for value in categories})),
                    }
                )
                row_index += 1
    return groups


def choose_canonical(rows):
    candidates = [row for row in rows if row["split"] == "train"]
    if not candidates:
        candidates = rows
    # Prefer the copy with the most complete annotation; then the earliest row.
    return sorted(candidates, key=lambda row: (-row["n_boxes"], row["row_index"]))[0]


def add_unique_prefix(directory, suffix):
    candidate = directory.with_name("{}{}".format(directory.name, suffix))
    counter = 2
    while candidate.exists():
        candidate = directory.with_name("{}{}-{}".format(directory.name, suffix, counter))
        counter += 1
    return candidate


def main():
    args = parse_args()
    source = Path(args.source).resolve()
    output = Path(args.out).resolve()
    files = sorted(source.glob("train-*.parquet"))
    if not files:
        raise SystemExit("No train-*.parquet files found in {}".format(source))
    if not 1 <= args.quality <= 100:
        raise SystemExit("--quality must be between 1 and 100")
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                "Output already exists: {}. Use --overwrite to move it aside.".format(output)
            )
        backup = add_unique_prefix(
            output, ".backup-{}".format(datetime.now().strftime("%Y%m%d-%H%M%S"))
        )
        output.rename(backup)
        print("Existing output moved to {}".format(backup))

    started = time.perf_counter()
    print("Reading {} parquet file(s) ...".format(len(files)))
    groups = read_groups(files)
    duplicated_rows = sum(len(rows) - 1 for rows in groups.values())
    cross_split_groups = sum(
        1 for rows in groups.values() if len({row["split"] for row in rows}) > 1
    )
    conflicting_groups = sum(
        1 for rows in groups.values() if len({row["label_set"] for row in rows}) > 1
    )
    canonical = {}
    for key, rows in groups.items():
        best = choose_canonical(rows)
        canonical[best["row_index"]] = {
            "md5": key,
            "source_split": best["split"],
            "n_rows": len(rows),
        }

    for directory in ("images/train", "images/val", "labels/train", "labels/val"):
        (output / directory).mkdir(parents=True, exist_ok=True)

    counters = {"train": 0, "val": 0}
    image_counts = Counter()
    box_counts = Counter()
    box_counts_by_split = defaultdict(Counter)
    image_counts_by_split = defaultdict(Counter)
    clipped_total = 0
    skipped_total = 0
    manifest = []
    row_index = 0
    for parquet_path in files:
        parquet = pq.ParquetFile(parquet_path)
        batches = parquet.iter_batches(batch_size=128, columns=["image", "objects", "split"])
        for batch in batches:
            for row in batch.to_pylist():
                meta = canonical.get(row_index)
                out_row_index = row_index
                row_index += 1
                if meta is None:
                    continue
                split = "train" if meta["source_split"] == "train" else "val"
                raw = row["image"]["bytes"]
                with Image.open(io.BytesIO(raw)) as source_image:
                    image = to_rgb(source_image)
                    width, height = image.size
                    objects = row.get("objects") or {}
                    bboxes = objects.get("bbox") or []
                    categories = objects.get("categories") or []
                    lines, clipped, skipped = yolo_lines(bboxes, categories, width, height)
                    name = "{}_{:05d}".format(split, counters[split])
                    image_path = output / "images" / split / (name + ".jpg")
                    label_path = output / "labels" / split / (name + ".txt")
                    image.save(image_path, format="JPEG", quality=args.quality, subsampling=0)
                    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

                counters[split] += 1
                image_counts[split] += 1
                box_counts[split] += len(lines)
                clipped_total += clipped
                skipped_total += skipped
                for class_id in set(int(value) for value in categories):
                    image_counts_by_split[split][class_id] += 1
                for line in lines:
                    box_counts_by_split[split][int(line.split()[0])] += 1
                manifest.append(
                    {
                        "output": "images/{}/{}.jpg".format(split, name),
                        "md5": meta["md5"],
                        "source_split": meta["source_split"],
                        "source_file": parquet_path.name,
                        "source_row": out_row_index,
                        "width": width,
                        "height": height,
                        "boxes": len(lines),
                        "source_duplicate_rows": meta["n_rows"],
                        "classes": ";".join(CLASS_NAMES[int(value)] for value in sorted(set(categories))),
                    }
                )

    written = sum(counters.values())
    if written != len(groups):
        raise SystemExit(
            "Wrote {} images but found {} unique image hashes".format(written, len(groups))
        )

    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    yaml_path = output / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "path: {}".format(output.as_posix()),
                "train: images/train",
                "val: images/val",
                "nc: {}".format(len(CLASS_NAMES)),
                "names:",
            ]
            + ["  {}: {}".format(index, name) for index, name in enumerate(CLASS_NAMES)]
        )
        + "\n",
        encoding="utf-8",
    )

    stats = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(source),
        "class_names": list(CLASS_NAMES),
        "source_rows": sum(len(rows) for rows in groups.values()),
        "unique_images": len(groups),
        "duplicate_rows_removed": duplicated_rows,
        "cross_split_duplicate_groups": cross_split_groups,
        "groups_with_conflicting_class_sets": conflicting_groups,
        "splits": {
            split: {
                "images": image_counts[split],
                "boxes": box_counts[split],
                "classes": {
                    CLASS_NAMES[index]: count
                    for index, count in sorted(image_counts_by_split[split].items())
                },
                "box_classes": {
                    CLASS_NAMES[index]: count
                    for index, count in sorted(box_counts_by_split[split].items())
                },
            }
            for split in ("train", "val")
        },
        "boxes_clipped": clipped_total,
        "boxes_skipped": skipped_total,
        "notes": [
            "Exact duplicates are identified by MD5 of image bytes.",
            "If a duplicate group occurs in both source splits, the training copy is kept.",
            "The source validation split is capture-session-level; see the dataset card.",
        ],
    }
    (output / "dataset_info.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Unique images: {} (removed {} duplicate rows)".format(len(groups), duplicated_rows))
    print("Cross-split duplicate groups (assigned to train): {}".format(cross_split_groups))
    print("Train/val images: {} / {}".format(counters["train"], counters["val"]))
    for split in ("train", "val"):
        print(
            "{} classes (images): {}".format(
                split,
                ", ".join(
                    "{}={}".format(CLASS_NAMES[index], image_counts_by_split[split][index])
                    for index in range(len(CLASS_NAMES))
                ),
            )
        )
    print("Data YAML: {}".format(yaml_path))
    print("Manifest: {}".format(output / "manifest.csv"))
    print("Done in {:.1f}s".format(time.perf_counter() - started))


if __name__ == "__main__":
    main()
