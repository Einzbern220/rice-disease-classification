"""Classify one rice image with a trained checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from rice_common import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_checkpoint,
    resolve_device,
    restore_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict the class of one image.")
    parser.add_argument("--weights", required=True, help="path to best.pt")
    parser.add_argument("--image", required=True, help="path to a JPEG/PNG/... image")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    return parser.parse_args()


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
        return image.copy()


@torch.inference_mode()
def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        raise SystemExit("Image not found: {}".format(image_path))

    checkpoint = load_checkpoint(Path(args.weights))
    class_names = list(checkpoint["class_names"])
    if not 1 <= args.topk <= len(class_names):
        raise SystemExit("--topk must be between 1 and {}".format(len(class_names)))

    input_size = int(checkpoint["input_size"])
    mean = tuple(checkpoint.get("mean", IMAGENET_MEAN))
    std = tuple(checkpoint.get("std", IMAGENET_STD))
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

    image = open_rgb(image_path)
    tensor = transform(image).unsqueeze(0)
    device = resolve_device(args.device)
    model = restore_model(checkpoint)
    model.to(device)
    model.eval()
    logits = model(tensor.to(device))
    probabilities = torch.softmax(logits, dim=1)[0].cpu()

    values, indices = probabilities.topk(args.topk)
    predictions = [
        {
            "class_name": class_names[int(index)],
            "probability": float(value),
        }
        for value, index in zip(values, indices)
    ]

    if args.json:
        print(
            json.dumps(
                {"image": str(image_path), "predictions": predictions},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print("Image: {}".format(image_path))
        for rank, prediction in enumerate(predictions, start=1):
            print(
                "{}. {:<20} {:.4f}".format(
                    rank, prediction["class_name"], prediction["probability"]
                )
            )


if __name__ == "__main__":
    main()
