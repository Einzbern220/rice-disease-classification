"""Evaluate a saved rice-disease checkpoint with per-class metrics."""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from rice_common import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_checkpoint,
    resolve_device,
    restore_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--weights", required=True, help="path to best.pt")
    parser.add_argument("--split", default="val", help="dataset split to evaluate (default: val)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--output",
        default=None,
        help="metrics JSON path (default: <weights dir>/<split>_metrics.json)",
    )
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if args.workers < 0:
        raise SystemExit("--workers cannot be negative")

    weights_path = Path(args.weights).resolve()
    checkpoint = load_checkpoint(weights_path)
    class_names = list(checkpoint["class_names"])
    input_size = int(checkpoint["input_size"])
    mean = tuple(checkpoint.get("mean", IMAGENET_MEAN))
    std = tuple(checkpoint.get("std", IMAGENET_STD))

    split_dir = (Path(args.data) / args.split).resolve()
    if not split_dir.is_dir():
        raise SystemExit("Dataset split not found: {}".format(split_dir))

    transform = transforms.Compose(
        [
            transforms.Resize(
                input_size + 32,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    dataset = datasets.ImageFolder(str(split_dir), transform=transform)
    if dataset.classes != class_names:
        raise SystemExit(
            "Dataset classes do not match the checkpoint.\n"
            "dataset: {}\ncheckpoint: {}".format(dataset.classes, class_names)
        )

    device = resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    model = restore_model(checkpoint)
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    targets_all = []
    predictions_all = []
    for images, targets in tqdm(loader, desc="evaluate", unit="batch"):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        predictions_all.extend(logits.argmax(dim=1).cpu().tolist())
        targets_all.extend(targets.tolist())

    accuracy = float(accuracy_score(targets_all, predictions_all))
    macro_f1 = float(
        f1_score(targets_all, predictions_all, average="macro", zero_division=0)
    )
    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        targets_all,
        predictions_all,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0,
    )
    matrix = confusion_matrix(
        targets_all, predictions_all, labels=list(range(len(class_names)))
    )

    metrics = {
        "checkpoint": str(weights_path),
        "split": args.split,
        "num_images": len(dataset),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "class_names": class_names,
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(per_class_f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": {
            "labels": class_names,
            "rows_are_true_labels": True,
            "values": matrix.tolist(),
        },
    }

    output_path = (
        Path(args.output).resolve()
        if args.output
        else weights_path.parent / "{}_metrics.json".format(args.split)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    width = max(16, max(len(name) for name in class_names) + 2)
    header = "{:<{w}} {:>9} {:>9} {:>9} {:>9}".format(
        "class", "precision", "recall", "f1", "support", w=width
    )
    print("Images: {} | accuracy: {:.4f} | macro-F1: {:.4f}".format(
        len(dataset), accuracy, macro_f1
    ))
    print(header)
    print("-" * len(header))
    for index, name in enumerate(class_names):
        print(
            "{:<{w}} {:>9.4f} {:>9.4f} {:>9.4f} {:>9d}".format(
                name,
                precision[index],
                recall[index],
                per_class_f1[index],
                support[index],
                w=width,
            )
        )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(" " * width + " ".join("{:>3}".format(i) for i in range(len(class_names))))
    for index, name in enumerate(class_names):
        print("{:<{w}} {}".format(
            name, " ".join("{:>3d}".format(value) for value in matrix[index]), w=width
        ))
    print("Metrics written to: {}".format(output_path))


if __name__ == "__main__":
    main()
