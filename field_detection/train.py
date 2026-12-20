"""Train a YOLO detector for field rice pests and diseases."""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO model on the field rice dataset.")
    parser.add_argument("--data", default="data/field_yolo/data.yaml")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO checkpoint or model name")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="use 0 on memory-constrained Windows")
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/field_detection")
    parser.add_argument("--name", default="yolo11n_640")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data = Path(args.data).resolve()
    if not data.is_file():
        raise SystemExit("Data YAML not found: {}".format(data))
    if args.epochs < 1 or args.imgsz < 64 or args.batch < 1:
        raise SystemExit("--epochs and --batch must be positive; --imgsz must be >= 64")

    project = str(Path(args.project).resolve())
    model = YOLO(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=project,
        name=args.name,
        exist_ok=False,
        patience=args.patience,
        seed=args.seed,
        amp=not args.no_amp,
        cache=False,
        plots=True,
        verbose=True,
    )

    save_dir = Path(model.trainer.save_dir).resolve()
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit("Training finished without producing {}".format(best))

    # Re-evaluate the selected checkpoint with the same validation protocol.
    selected = YOLO(str(best))
    metrics = selected.val(
        data=str(data),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=project,
        name=args.name + "_val",
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    box = metrics.box
    names = metrics.names
    summary = {
        "best_weights": str(best),
        "data": str(data),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "epochs_requested": args.epochs,
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "map75": float(box.map75),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_map50_95": {
            names[int(index)]: float(value) for index, value in enumerate(box.maps)
        },
    }
    metrics_path = save_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Best weights: {}".format(best))
    print("Validation mAP50: {:.4f}".format(summary["map50"]))
    print("Validation mAP50-95: {:.4f}".format(summary["map50_95"]))
    print("Metrics: {}".format(metrics_path))


if __name__ == "__main__":
    main()
