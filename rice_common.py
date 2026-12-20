"""Shared model and checkpoint helpers for the rice leaf dataset."""

import hashlib
import http.client
import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_ARCHS = ("resnet18", "mobilenet_v3_large", "efficientnet_b0")


def _build_backbone(arch, weights):
    if arch == "resnet18":
        return models.resnet18(weights=weights)
    if arch == "mobilenet_v3_large":
        return models.mobilenet_v3_large(weights=weights)
    if arch == "efficientnet_b0":
        return models.efficientnet_b0(weights=weights)
    raise ValueError(
        "Unsupported architecture {!r}; choose one of {}".format(arch, SUPPORTED_ARCHS)
    )


def _imagenet_weights(arch):
    if arch == "resnet18":
        return models.ResNet18_Weights.DEFAULT
    if arch == "mobilenet_v3_large":
        return models.MobileNet_V3_Large_Weights.DEFAULT
    if arch == "efficientnet_b0":
        return models.EfficientNet_B0_Weights.DEFAULT
    raise ValueError(
        "Unsupported architecture {!r}; choose one of {}".format(arch, SUPPORTED_ARCHS)
    )


def _replace_classifier(model, arch, num_classes):
    if arch == "resnet18":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _cache_file_for_url(url):
    filename = url.rstrip("/").rsplit("/", 1)[-1]
    return Path(torch.hub.get_dir()) / "checkpoints" / filename


def _download_weights_with_requests(url, destination):
    """Fallback downloader for networks where urllib fails during TLS setup."""
    try:
        import requests
    except ImportError as error:
        raise RuntimeError(
            "requests is required for the fallback download; run "
            "'python -m pip install requests' or pass --pretrained PATH."
        ) from error

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        digest.update(chunk)

        prefix = destination.name.rsplit("-", 1)[-1].rsplit(".", 1)[0]
        if len(prefix) == 8 and all(char in "0123456789abcdef" for char in prefix):
            if not digest.hexdigest().startswith(prefix):
                raise RuntimeError(
                    "SHA-256 prefix mismatch for {}; download may be corrupted.".format(
                        destination
                    )
                )
        os.replace(str(temporary), str(destination))
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def _load_local_state_dict(path):
    """Load a plain torchvision ImageNet state dict saved with torch.save."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise ValueError("{} does not contain a state_dict".format(path))
    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in obj.items()
    }


def create_model(arch, num_classes, pretrained="none"):
    """Create a classifier.

    pretrained:
      - "DEFAULT": download and use torchvision ImageNet weights;
      - "none": random initialization;
      - path to a locally saved ImageNet state_dict.
    """
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(
            "Unsupported architecture {!r}; choose one of {}".format(arch, SUPPORTED_ARCHS)
        )
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    local_path = None
    if str(pretrained).lower() == "none":
        model = _build_backbone(arch, weights=None)
    elif str(pretrained).upper() == "DEFAULT":
        weights = _imagenet_weights(arch)
        try:
            model = _build_backbone(arch, weights=weights)
        except (OSError, http.client.HTTPException) as first_error:
            destination = _cache_file_for_url(weights.url)
            print(
                "[warn] torchvision weight download failed ({}); "
                "retrying with requests: {}".format(first_error, weights.url)
            )
            try:
                _download_weights_with_requests(weights.url, destination)
                model = _build_backbone(arch, weights=weights)
            except Exception as fallback_error:
                raise RuntimeError(
                    "Could not download ImageNet weights for {}.\n"
                    "torchvision error: {}\n"
                    "fallback error: {}\n"
                    "Download this file manually:\n  {}\n"
                    "Then run training with --pretrained path/to/{} "
                    "(or use --pretrained none to start from random weights).".format(
                        arch,
                        first_error,
                        fallback_error,
                        weights.url,
                        destination.name,
                    )
                ) from fallback_error
    else:
        local_path = Path(pretrained)
        if not local_path.is_file():
            raise FileNotFoundError(
                "Pretrained weights not found: {}. Use DEFAULT, none, or a local .pth file.".format(
                    local_path
                )
            )
        model = _build_backbone(arch, weights=None)

    if local_path is not None:
        state = _load_local_state_dict(str(local_path))
        own_state = model.state_dict()
        compatible = {
            key: value
            for key, value in state.items()
            if key in own_state and own_state[key].shape == value.shape
        }
        skipped = sorted(set(state) - set(compatible))
        if len(compatible) < len(own_state) // 2:
            raise ValueError(
                "Only {} of {} tensors in {} match {}; this does not look like a {} "
                "ImageNet checkpoint.".format(
                    len(compatible), len(own_state), local_path, arch, arch
                )
            )
        model.load_state_dict(compatible, strict=False)
        if skipped:
            print(
                "[warn] ignored {} incompatible/missing tensors from {}".format(
                    len(skipped), local_path
                )
            )

    return _replace_classifier(model, arch, num_classes)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = ("arch", "class_names", "input_size", "state_dict")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(
            "{} is not a checkpoint written by train.py (missing {}).".format(
                path, ", ".join(missing)
            )
        )
    return checkpoint


def restore_model(checkpoint):
    model = create_model(
        checkpoint["arch"],
        len(checkpoint["class_names"]),
        pretrained="none",
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device
