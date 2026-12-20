"""Detect rice-field pests and diseases with optional tiled inference and warnings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO


PEST_CLASSES = {"rice_leaf_roller", "rice_water_weevil", "rice_leafhopper"}
DISEASE_CLASSES = {"bacterial_blight", "brown_spot", "rice_blast"}
COLORS = {
    "rice_leaf_roller": (220, 38, 38),
    "rice_water_weevil": (234, 88, 12),
    "rice_leafhopper": (202, 138, 4),
    "bacterial_blight": (37, 99, 235),
    "brown_spot": (124, 58, 237),
    "rice_blast": (8, 145, 178),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Detect rice pests and diseases in a field photo.")
    parser.add_argument(
        "--weights",
        default=None,
        help="YOLO checkpoint (default: best.pt next to this script, otherwise runs/field_detection/yolo11n_640/weights/best.pt)",
    )
    parser.add_argument("--image", required=True, help="field photo or close-up image")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--tile-size",
        type=int,
        default=640,
        help="tile size for large photos; use 0 to run on the whole image",
    )
    parser.add_argument("--overlap", type=int, default=96, help="tile overlap in pixels")
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA device index")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--output", default=None, help="annotated image path")
    parser.add_argument("--json-output", default=None, help="JSON result path")
    return parser.parse_args()


def open_rgb(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
        return image.copy()


def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    step = max(1, tile - overlap)
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def iou_same_class(boxes, classes, iou_threshold):
    """Indices of lower-scoring boxes to keep after class-aware NMS."""
    order = np.argsort(boxes[:, 4])[::-1]
    keep = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_current = max(0.0, boxes[current, 2] - boxes[current, 0]) * max(
            0.0, boxes[current, 3] - boxes[current, 1]
        )
        area_rest = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
            0.0, boxes[rest, 3] - boxes[rest, 1]
        )
        union = area_current + area_rest - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        suppress = (classes[rest] == classes[current]) & (iou > iou_threshold)
        order = rest[~suppress]
    return sorted(keep, key=lambda index: float(boxes[index, 4]), reverse=True)


@torch.inference_mode()
def predict(args):
    if args.weights:
        weights = Path(args.weights)
    else:
        local_weights = Path(__file__).resolve().with_name("best.pt")
        weights = (
            local_weights
            if local_weights.is_file()
            else Path("runs/field_detection/yolo11n_640/weights/best.pt")
        )
    if not weights.is_file():
        raise SystemExit("Weights not found: {}".format(weights))
    image_path = Path(args.image)
    if not image_path.is_file():
        raise SystemExit("Image not found: {}".format(image_path))
    if not 0.0 < args.conf <= 1.0:
        raise SystemExit("--conf must be in (0, 1]")
    if args.tile_size < 0 or args.overlap < 0:
        raise SystemExit("--tile-size and --overlap cannot be negative")
    if args.tile_size and args.overlap >= args.tile_size:
        raise SystemExit("--overlap must be smaller than --tile-size")

    image = open_rgb(image_path)
    width, height = image.size
    model = YOLO(str(weights))
    names = model.names
    device = None if args.device == "auto" else args.device

    if args.tile_size and args.tile_size > 0:
        tile = args.tile_size
        xs = tile_starts(width, tile, args.overlap)
        ys = tile_starts(height, tile, args.overlap)
        crops = []
        for y0 in ys:
            for x0 in xs:
                crops.append((x0, y0, image.crop((x0, y0, min(x0 + tile, width), min(y0 + tile, height)))))
    else:
        crops = [(0, 0, image)]

    raw_boxes = []
    for x0, y0, crop in crops:
        results = model.predict(
            crop,
            imgsz=args.imgsz,
            conf=args.conf,
            device=device,
            verbose=False,
            max_det=args.max_det,
        )
        if not results:
            continue
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        for box, confidence, class_id in zip(xyxy, confidences, classes):
            raw_boxes.append(
                [
                    float(box[0]) + x0,
                    float(box[1]) + y0,
                    float(box[2]) + x0,
                    float(box[3]) + y0,
                    float(confidence),
                    int(class_id),
                ]
            )

    detections = []
    if raw_boxes:
        array = np.asarray(raw_boxes, dtype=np.float32)
        keep = iou_same_class(array, array[:, 5].astype(int), 0.5)
        for index in keep:
            x1, y1, x2, y2, confidence, class_id = array[index]
            class_name = names[int(class_id)]
            detections.append(
                {
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "confidence": round(float(confidence), 4),
                    "box_xyxy": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                }
            )

    counts = {}
    for detection in detections:
        name = detection["class_name"]
        counts[name] = counts.get(name, 0) + 1
    pest_names = sorted(name for name in counts if name in PEST_CLASSES)
    disease_names = sorted(name for name in counts if name in DISEASE_CLASSES)

    output_path = (
        Path(args.output)
        if args.output
        else image_path.with_name(image_path.stem + "_field_result.jpg")
    )
    json_path = (
        Path(args.json_output)
        if args.json_output
        else output_path.with_suffix(".json")
    )

    draw_image = image.copy()
    draw = ImageDraw.Draw(draw_image)
    line_width = max(2, min(10, min(width, height) // 300))
    font_size = max(12, min(28, min(width, height) // 40))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    for detection in detections:
        x1, y1, x2, y2 = detection["box_xyxy"]
        color = COLORS.get(detection["class_name"], (255, 255, 255))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = "{} {:.2f}".format(detection["class_name"], detection["confidence"])
        text_box = draw.textbbox((x1, y1), label, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        text_y = max(0, y1 - text_height - 4)
        draw.rectangle((x1, text_y, x1 + text_width + 6, text_y + text_height + 4), fill=color)
        draw.text((x1 + 3, text_y + 1), label, fill=(255, 255, 255), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    draw_image.save(output_path, quality=92)

    warning = {
        "detected": bool(detections),
        "level": "attention" if detections else "none",
        "pest_classes": pest_names,
        "disease_classes": disease_names,
        "message": (
            "检测到疑似水稻病虫害区域，请结合田间实际复核；结果不是实验室诊断。"
            if detections
            else "在当前置信度阈值下未检测到支持的病虫害类别，仍建议继续田间巡检。"
        ),
    }
    payload = {
        "image": str(image_path),
        "weights": str(weights),
        "image_size": [width, height],
        "conf_threshold": args.conf,
        "tile_size": args.tile_size,
        "tile_overlap": args.overlap,
        "detection_count": len(detections),
        "detections": detections,
        "class_counts": counts,
        "warning": warning,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Image: {} ({}x{})".format(image_path, width, height))
    print("Detections: {}".format(len(detections)))
    for name, count in sorted(counts.items()):
        print("  {}: {}".format(name, count))
    print("Warning: {}".format(warning["message"]))
    print("Annotated image: {}".format(output_path))
    print("JSON: {}".format(json_path))


def main():
    args = parse_args()
    predict(args)


if __name__ == "__main__":
    main()
