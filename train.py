"""Train a small image classifier for the rice leaf dataset."""

import argparse
import csv
import json
import os
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from rice_common import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_ARCHS,
    create_model,
    resolve_device,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(input_size):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                input_size,
                scale=(0.65, 1.0),
                ratio=(0.75, 1.3333),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(
                15,
                interpolation=InterpolationMode.BILINEAR,
                fill=255,
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(
                input_size + 32,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def make_loader(dataset, batch_size, workers, shuffle, cuda, seed=None):
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed if seed is not None else 0)
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": cuda,
        "drop_last": shuffle and len(dataset) > batch_size,
        "generator": generator,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def class_weights_from_counts(class_counts, num_classes, mode, device):
    if mode == "none":
        return None
    counts = np.asarray(class_counts, dtype=np.float64)
    total = counts.sum()
    weights = total / (num_classes * counts)
    if mode == "sqrt":
        weights = np.sqrt(weights)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def validate(model, loader, device, use_amp):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_predictions = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = F.cross_entropy(logits, targets, reduction="sum")
        batch_size = targets.size(0)
        total_loss += loss.item()
        total_samples += batch_size
        all_targets.extend(targets.detach().cpu().tolist())
        all_predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": float(accuracy_score(all_targets, all_predictions)),
        "macro_f1": float(
            f1_score(all_targets, all_predictions, average="macro", zero_division=0)
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a rice-disease image classifier with transfer learning.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default="data/processed", help="dataset root with train/ and val/")
    parser.add_argument("--arch", choices=SUPPORTED_ARCHS, default="resnet18")
    parser.add_argument(
        "--pretrained",
        default="DEFAULT",
        help="DEFAULT for ImageNet weights, none for random init, or a local state_dict path",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--workers",
        type=int,
        default=0 if os.name == "nt" else 4,
        help="DataLoader worker processes (default: 0 on Windows, 4 elsewhere)",
    )
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--class-weights",
        choices=("none", "sqrt", "inverse"),
        default="sqrt",
        help="loss weighting for the imbalanced classes (sqrt is the moderate default)",
    )
    parser.add_argument("--patience", type=int, default=5, help="early-stopping patience; 0 disables it")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu, or an explicit device")
    parser.add_argument("--no-amp", action="store_true", help="disable CUDA mixed precision")
    parser.add_argument(
        "--run-dir",
        default=None,
        help="output directory; defaults to runs/<arch>_<timestamp>",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2 (BatchNorm training needs >1)")
    if args.workers < 0:
        raise SystemExit("--workers cannot be negative")
    if args.patience < 0:
        raise SystemExit("--patience cannot be negative")
    if args.input_size < 64:
        raise SystemExit("--input-size must be at least 64")
    if args.lr <= 0:
        raise SystemExit("--lr must be positive")

    data = Path(args.data).resolve()
    train_dir = data / "train"
    val_dir = data / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise SystemExit(
            "Dataset must contain train/ and val/: {}\n"
            "Run prepare_data.py first.".format(data)
        )

    if args.run_dir is not None:
        run_dir = Path(args.run_dir).resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = (Path("runs") / "{}_{}".format(args.arch, timestamp)).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(
            "Run directory is not empty: {}\n"
            "Use a new --run-dir so previous results are not overwritten.".format(run_dir)
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    seed_everything(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_transform, eval_transform = build_transforms(args.input_size)
    train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=eval_transform)

    if train_dataset.classes != val_dataset.classes:
        raise SystemExit(
            "Class folders differ between train and val.\n"
            "train: {}\nval: {}\n"
            "Run prepare_data.py again to normalize the class names.".format(
                train_dataset.classes, val_dataset.classes
            )
        )
    if len(train_dataset.classes) < 2:
        raise SystemExit("At least two classes are required.")
    class_names = train_dataset.classes

    counts = [Counter(train_dataset.targets)[index] for index in range(len(class_names))]
    class_weights = class_weights_from_counts(
        counts, len(class_names), args.class_weights, device
    )

    train_loader = make_loader(
        train_dataset,
        args.batch_size,
        args.workers,
        shuffle=True,
        cuda=device.type == "cuda",
        seed=args.seed,
    )
    val_loader = make_loader(
        val_dataset,
        args.batch_size,
        args.workers,
        shuffle=False,
        cuda=device.type == "cuda",
    )

    model = create_model(args.arch, len(class_names), pretrained=args.pretrained)
    model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    with (run_dir / "args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)

    history_path = run_dir / "history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "val_acc",
                "val_macro_f1",
                "lr",
                "seconds",
            ],
        )
        writer.writeheader()

    print("Device: {} | AMP: {} | Architecture: {} ({:,} params)".format(
        device, use_amp, args.arch, parameter_count
    ))
    print("Dataset: {} train / {} val images | {} classes".format(
        len(train_dataset), len(val_dataset), len(class_names)
    ))
    for index, name in enumerate(class_names):
        print("  [{}] {}: {} train".format(index, name, counts[index]))
    if class_weights is not None:
        print("Loss weights: {}".format(
            ", ".join("{}={:.3f}".format(name, value) for name, value in
                      zip(class_names, class_weights.detach().cpu().tolist()))
        ))
    print("Run directory: {}".format(run_dir))

    best_metric = -1.0
    best_epoch = None
    best_weights_path = run_dir / "best.pt"
    epochs_without_improvement = 0
    epochs_run = 0
    started_training = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epochs_run = epoch
        epoch_started = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_samples = 0

        progress = tqdm(
            train_loader,
            total=len(train_loader),
            desc="train {:02d}/{:02d}".format(epoch, args.epochs),
            leave=False,
        )
        for images, targets in progress:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        train_loss = total_loss / max(1, total_samples)
        metrics = validate(model, val_loader, device, use_amp)
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.perf_counter() - epoch_started
        epochs_without_improvement += 1

        improved = metrics["macro_f1"] > best_metric + 1e-6
        if improved:
            best_metric = metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "arch": args.arch,
                "class_names": list(class_names),
                "input_size": args.input_size,
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
                "state_dict": {
                    key: value.detach().cpu() for key, value in model.state_dict().items()
                },
                "epoch": epoch,
                "val_macro_f1": metrics["macro_f1"],
                "val_accuracy": metrics["accuracy"],
                "trained_at": datetime.now().isoformat(timespec="seconds"),
            }
            temporary = best_weights_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary)
            os.replace(temporary, best_weights_path)

        with history_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_acc",
                    "val_macro_f1",
                    "lr",
                    "seconds",
                ],
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": "{:.6f}".format(train_loss),
                    "val_loss": "{:.6f}".format(metrics["loss"]),
                    "val_acc": "{:.6f}".format(metrics["accuracy"]),
                    "val_macro_f1": "{:.6f}".format(metrics["macro_f1"]),
                    "lr": "{:.8g}".format(learning_rate),
                    "seconds": "{:.2f}".format(elapsed),
                }
            )

        print(
            "Epoch {:02d}/{:02d} | train_loss {:.4f} | val_loss {:.4f} | "
            "val_acc {:.4f} | val_macro_f1 {:.4f} | lr {:.2e} | {:.1f}s{}".format(
                epoch,
                args.epochs,
                train_loss,
                metrics["loss"],
                metrics["accuracy"],
                metrics["macro_f1"],
                learning_rate,
                elapsed,
                " | best" if improved else "",
            )
        )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(
                "Early stopping: no macro-F1 improvement for {} epoch(s).".format(
                    epochs_without_improvement
                )
            )
            break

    total_elapsed = time.perf_counter() - started_training
    summary = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_metric,
        "epochs_run": epochs_run,
        "total_seconds": total_elapsed,
        "best_weights": str(best_weights_path),
        "class_names": list(class_names),
        "architecture": args.arch,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("Training finished in {:.1f}s.".format(total_elapsed))
    print("Best val macro-F1: {:.4f} at epoch {}".format(best_metric, best_epoch))
    print("Best weights: {}".format(best_weights_path))
    print("History: {}".format(history_path))


if __name__ == "__main__":
    main()
