"""Extract WikiArt image features with VGG16, OpenCLIP, or DINOv3.

All three model families use the same VGG16 center-crop preprocessing. The output
naming convention follows the original StyleRAG implementation. By default, each
``.npy`` file is written next to its source image. ``--output-root`` can keep
generated files in a separate directory while preserving the WikiArt structure.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VGG16_FEATURE_COUNT = 13

OPEN_CLIP_MODELS = ("ViT-B-32", "ViT-L-14", "ViT-H-14")
OPEN_CLIP_PRETRAINED = {
    "ViT-B-32": "laion2b_s34b_b79k",
    "ViT-L-14": "laion2b_s32b_b82k",
    "ViT-H-14": "laion2b_s32b_b79k",
}
OPEN_CLIP_WEIGHT_FILES = {
    "ViT-B-32": "CLIP-ViT-B-32-laion2B-s34B-b79K.safetensors",
    "ViT-L-14": "CLIP-ViT-L-14-laion2B-s32B-b82K.safetensors",
    "ViT-H-14": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
}

DEFAULT_DINO_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_FEATURE_TYPES = (
    "pooled",
    "cls",
    "mean_patch",
    "max_patch",
    "cls_mean_patch",
    "cls_max_patch",
    "register_mean",
    "cls_register",
    "patch",
    "last_hidden",
)


class WikiArtDataset(Dataset):
    """Load images listed by WikiArt's ``filenames.json`` metadata."""

    def __init__(
        self,
        filenames: Sequence[Path],
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.filenames = list(filenames)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        filename = self.filenames[index]
        with Image.open(filename) as opened_image:
            image = opened_image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, str(filename)


class VGG16Features(nn.Module):
    """Return the 13 convolution outputs immediately before VGG16 ReLUs."""

    def __init__(self, features: nn.Sequential) -> None:
        super().__init__()
        self.features = features

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        for layer in self.features:
            # torchvision's ReLUs are in-place, so clone the pre-ReLU value.
            if isinstance(layer, nn.ReLU):
                outputs.append(images.clone())
            images = layer(images)
        return outputs


@dataclass(frozen=True)
class SaveSpec:
    suffix: str
    feature_count: int


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is unavailable; falling back from {device_name!r} to CPU.")
        return torch.device("cpu")
    return torch.device(device_name)


def load_wikiart_filenames(root: Path, max_images: int | None = None) -> list[Path]:
    metadata_path = root / "filenames.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"WikiArt metadata was not found: {metadata_path}")

    with metadata_path.open(encoding="utf-8") as file:
        relative_names = json.load(file)
    if not isinstance(relative_names, list):
        raise ValueError(f"Expected a JSON list in {metadata_path}")

    filenames = []
    for relative_name in relative_names:
        if not isinstance(relative_name, str):
            raise ValueError(f"Non-string filename in {metadata_path}: {relative_name!r}")
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe filename in {metadata_path}: {relative_name!r}")
        if relative_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {relative_name}")
        filenames.append(root / relative_path)

    if max_images is not None:
        filenames = filenames[:max_images]
    return filenames


def output_stem(source: Path, wikiart_root: Path, output_root: Path | None) -> Path:
    destination = (
        source
        if output_root is None
        else output_root / source.relative_to(wikiart_root)
    )
    return destination.with_suffix("")


def output_paths(
    source: Path,
    wikiart_root: Path,
    output_root: Path | None,
    spec: SaveSpec,
    save_images: bool,
) -> list[Path]:
    stem = output_stem(source, wikiart_root, output_root)
    paths = [
        Path(f"{stem}{spec.suffix}_{index}.npy")
        for index in range(spec.feature_count)
    ]
    if save_images:
        paths.append(Path(f"{stem}{spec.suffix}_image.npy"))
    return paths


def select_pending_files(
    sources: Sequence[Path],
    wikiart_root: Path,
    output_root: Path | None,
    spec: SaveSpec,
    save_images: bool,
    overwrite: bool,
) -> list[Path]:
    if overwrite:
        return list(sources)
    return [
        source
        for source in sources
        if not all(
            path.is_file()
            for path in output_paths(
                source, wikiart_root, output_root, spec, save_images
            )
        )
    ]


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu()
    # NumPy has no native bfloat16 dtype.
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    return tensor.numpy()


def atomic_save(path: Path, array: np.ndarray, overwrite: bool) -> None:
    """Write one NumPy array atomically so interrupted runs can be resumed."""
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as file:
            np.save(file, array)
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def make_dataloader(
    filenames: Sequence[Path],
    transform,
    args: argparse.Namespace,
    collate_fn=None,
) -> DataLoader:
    dataset = WikiArtDataset(filenames, transform=transform)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(args.device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )


def save_batch(
    features: Sequence[torch.Tensor],
    preprocessed_images: torch.Tensor,
    filenames: Sequence[str],
    spec: SaveSpec,
    args: argparse.Namespace,
    executor: ThreadPoolExecutor,
) -> None:
    if len(features) != spec.feature_count:
        raise RuntimeError(
            f"Expected {spec.feature_count} feature tensors, got {len(features)}"
        )

    feature_arrays = [tensor_to_numpy(feature) for feature in features]
    image_array = tensor_to_numpy(preprocessed_images) if args.save_images else None
    batch_size = len(filenames)
    if any(feature.shape[0] != batch_size for feature in feature_arrays):
        raise RuntimeError("Feature batch size does not match the filename batch size")
    if image_array is not None and image_array.shape[0] != batch_size:
        raise RuntimeError("Image batch size does not match the filename batch size")

    futures = []
    for batch_index, filename in enumerate(filenames):
        paths = output_paths(
            Path(filename),
            args.wikiart_root,
            args.output_root,
            spec,
            args.save_images,
        )
        for feature_index, feature_array in enumerate(feature_arrays):
            futures.append(
                executor.submit(
                    atomic_save,
                    paths[feature_index],
                    feature_array[batch_index],
                    args.overwrite,
                )
            )
        if image_array is not None:
            image_hwc = np.transpose(image_array[batch_index], (1, 2, 0))
            futures.append(
                executor.submit(atomic_save, paths[-1], image_hwc, args.overwrite)
            )

    for future in as_completed(futures):
        future.result()


def process_model(
    label: str,
    filenames: Sequence[Path],
    transform,
    extract_batch: Callable[[object], tuple[Sequence[torch.Tensor], torch.Tensor]],
    spec: SaveSpec,
    args: argparse.Namespace,
    collate_fn=None,
) -> None:
    pending = select_pending_files(
        filenames,
        args.wikiart_root,
        args.output_root,
        spec,
        args.save_images,
        args.overwrite,
    )
    skipped = len(filenames) - len(pending)
    print(f"[{label}] images={len(filenames)}, completed={skipped}, pending={len(pending)}")
    if not pending:
        return

    dataloader = make_dataloader(pending, transform, args, collate_fn=collate_fn)
    start_time = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.write_workers) as executor:
        for batch_index, (images, batch_filenames) in enumerate(dataloader):
            features, preprocessed_images = extract_batch(images)
            save_batch(
                features,
                preprocessed_images,
                batch_filenames,
                spec,
                args,
                executor,
            )

            processed = min((batch_index + 1) * args.batch_size, len(pending))
            elapsed = time.monotonic() - start_time
            estimated_total = elapsed * len(pending) / max(processed, 1)
            elapsed_text = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            total_text = time.strftime("%H:%M:%S", time.gmtime(estimated_total))
            print(
                f"[{label}] Processed {processed}/{len(pending)} images, "
                f"time: {elapsed_text} / {total_text}",
                flush=True,
            )


class CenterCropToSquare:
    def __call__(self, image: Image.Image) -> Image.Image:
        import torchvision.transforms.functional as transform_functional

        side = min(image.size)
        return transform_functional.center_crop(image, side)


def build_center_crop_transform():
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    return transforms.Compose(
        [
            CenterCropToSquare(),
            transforms.Resize(
                (224, 224), interpolation=InterpolationMode.LANCZOS
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )


def load_vgg16() -> VGG16Features:
    from torchvision import models

    try:
        backbone = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    except AttributeError:  # torchvision < 0.13
        backbone = models.vgg16(pretrained=True)
    return VGG16Features(backbone.features)


def run_vgg16(filenames: Sequence[Path], args: argparse.Namespace) -> None:
    spec = SaveSpec(f"_vgg16_{args.prepro}", VGG16_FEATURE_COUNT)
    pending = select_pending_files(
        filenames,
        args.wikiart_root,
        args.output_root,
        spec,
        args.save_images,
        args.overwrite,
    )
    if not pending:
        print(f"[vgg16] images={len(filenames)}, completed={len(filenames)}, pending=0")
        return

    print("[vgg16] Loading ImageNet-pretrained VGG16")
    model = load_vgg16().to(args.device).eval()
    transform = build_center_crop_transform()

    def extract(images: torch.Tensor):
        images = images.to(args.device, non_blocking=True)
        with torch.inference_mode():
            features = model(images)
        return features, images

    process_model("vgg16", filenames, transform, extract, spec, args)
    del model
    release_device_memory(args.device)


def resolve_open_clip_pretrained(model_name: str, requested: str | None) -> str:
    if requested:
        return requested
    local_weights = (
        Path(__file__).resolve().parent
        / "weights"
        / OPEN_CLIP_WEIGHT_FILES[model_name]
    )
    if local_weights.is_file():
        return str(local_weights)
    return OPEN_CLIP_PRETRAINED[model_name]


def run_open_clip(filenames: Sequence[Path], args: argparse.Namespace) -> None:
    try:
        import open_clip
    except ImportError as error:
        raise RuntimeError(
            "OpenCLIP extraction requires the 'open_clip_torch' package"
        ) from error

    model_name = args.open_clip_model
    spec = SaveSpec(f"_{model_name}_center_crop", 1)
    pending = select_pending_files(
        filenames,
        args.wikiart_root,
        args.output_root,
        spec,
        args.save_images,
        args.overwrite,
    )
    if not pending:
        print(f"[open_clip] images={len(filenames)}, completed={len(filenames)}, pending=0")
        return

    pretrained = resolve_open_clip_pretrained(model_name, args.open_clip_pretrained)
    print(f"[open_clip] Loading {model_name} ({pretrained})")
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(args.device).eval()
    preprocess = build_center_crop_transform()

    def extract(images: torch.Tensor):
        images = images.to(args.device, non_blocking=True)
        amp_context = (
            torch.autocast(device_type="cuda")
            if args.device.type == "cuda" and not args.no_amp
            else nullcontext()
        )
        with torch.inference_mode(), amp_context:
            features = model.encode_image(images)
        return [features], images

    process_model("open_clip", filenames, preprocess, extract, spec, args)
    del model
    release_device_memory(args.device)


def get_dino_token_groups(outputs, inputs, model):
    last_hidden = getattr(outputs, "last_hidden_state", None)
    if last_hidden is None:
        raise RuntimeError(
            "This DINOv3 feature type requires ViT token outputs. "
            "Use a DINOv3 ViT model or select feature_type='pooled'."
        )

    cls_token = last_hidden[:, 0, :]
    register_count = int(getattr(model.config, "num_register_tokens", 0) or 0)
    register_tokens = (
        last_hidden[:, 1 : 1 + register_count, :] if register_count else None
    )
    patch_tokens = last_hidden[:, 1 + register_count :, :]

    patch_size = getattr(model.config, "patch_size", 16)
    if isinstance(patch_size, (tuple, list)):
        patch_height, patch_width = map(int, patch_size)
    else:
        patch_height = patch_width = int(patch_size)
    _, _, image_height, image_width = inputs["pixel_values"].shape
    grid_height = image_height // patch_height
    grid_width = image_width // patch_width
    expected_count = grid_height * grid_width
    if patch_tokens.shape[1] != expected_count:
        raise RuntimeError(
            f"Patch-token count mismatch: got {patch_tokens.shape[1]}, expected "
            f"{expected_count} for image size {image_height}x{image_width} and "
            f"patch size {patch_height}x{patch_width}."
        )
    patch_grid = patch_tokens.unflatten(1, (grid_height, grid_width))
    return cls_token, register_tokens, patch_tokens, patch_grid


def select_dino_feature(outputs, inputs, model, feature_type: str) -> torch.Tensor:
    if feature_type == "pooled":
        feature = getattr(outputs, "pooler_output", None)
        if feature is None:
            raise RuntimeError("The selected DINOv3 model did not return pooler_output")
        return feature

    cls_token, register_tokens, patch_tokens, patch_grid = get_dino_token_groups(
        outputs, inputs, model
    )
    if feature_type == "cls":
        return cls_token
    if feature_type == "mean_patch":
        return patch_tokens.mean(dim=1)
    if feature_type == "max_patch":
        return patch_tokens.max(dim=1).values
    if feature_type == "cls_mean_patch":
        return torch.cat([cls_token, patch_tokens.mean(dim=1)], dim=-1)
    if feature_type == "cls_max_patch":
        return torch.cat([cls_token, patch_tokens.max(dim=1).values], dim=-1)
    if feature_type == "register_mean":
        if register_tokens is None:
            raise RuntimeError("The selected model has no register tokens")
        return register_tokens.mean(dim=1)
    if feature_type == "cls_register":
        if register_tokens is None:
            raise RuntimeError("The selected model has no register tokens")
        return torch.cat([cls_token, register_tokens.flatten(1)], dim=-1)
    if feature_type == "patch":
        return patch_grid
    if feature_type == "last_hidden":
        return outputs.last_hidden_state
    raise ValueError(f"Unknown DINOv3 feature type: {feature_type}")


def normalize_vector_feature(feature: torch.Tensor, normalize: bool) -> torch.Tensor:
    if normalize and feature.ndim == 2:
        return F.normalize(feature, p=2, dim=-1)
    return feature


def run_dinov3(filenames: Sequence[Path], args: argparse.Namespace) -> None:
    try:
        from transformers import AutoModel
    except ImportError as error:
        raise RuntimeError(
            "DINOv3 extraction requires a recent version of the 'transformers' package"
        ) from error

    safe_model_name = args.dino_model.replace("/", "_")
    normalization = "l2norm" if args.normalize else "raw"
    spec = SaveSpec(
        f"_{safe_model_name}_{args.feature_type}_{normalization}", 1
    )
    pending = select_pending_files(
        filenames,
        args.wikiart_root,
        args.output_root,
        spec,
        args.save_images,
        args.overwrite,
    )
    if not pending:
        print(f"[dinov3] images={len(filenames)}, completed={len(filenames)}, pending=0")
        return

    token = os.environ.get("HF_TOKEN") or None
    print(f"[dinov3] Loading {args.dino_model}")
    model = AutoModel.from_pretrained(args.dino_model, token=token)
    model = model.to(args.device).eval()
    preprocess = build_center_crop_transform()

    amp_dtypes = {"float16": torch.float16, "bfloat16": torch.bfloat16}

    def extract(images: torch.Tensor):
        images = images.to(args.device, non_blocking=True)
        inputs = {"pixel_values": images}
        amp_context = (
            torch.autocast(
                device_type="cuda", dtype=amp_dtypes[args.dino_amp_dtype]
            )
            if args.device.type == "cuda"
            and not args.no_amp
            and args.dino_amp_dtype != "none"
            else nullcontext()
        )
        with torch.inference_mode(), amp_context:
            outputs = model(**inputs)
            feature = select_dino_feature(
                outputs, inputs, model, args.feature_type
            )
            feature = normalize_vector_feature(feature, args.normalize)
        return [feature], inputs["pixel_values"]

    process_model(
        "dinov3",
        filenames,
        transform=preprocess,
        extract_batch=extract,
        spec=spec,
        args=args,
    )
    del model
    release_device_memory(args.device)


def release_device_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Save VGG16, OpenCLIP, and/or DINOv3 features for WikiArt images."
    )
    parser.add_argument(
        "--model",
        choices=["vgg16", "open_clip", "dinov3", "all"],
        default="vgg16",
        help="Feature extractor to run (default: vgg16)",
    )
    parser.add_argument(
        "--wikiart-root",
        "--wikiart_root",
        "--style-root",
        "--style_root",
        dest="wikiart_root",
        type=Path,
        required=True,
        help="Directory containing filenames.json and WikiArt images",
    )
    parser.add_argument(
        "--output-root",
        "--output_root",
        dest="output_root",
        type=Path,
        default=None,
        help="Optional separate output directory (default: next to each image)",
    )
    parser.add_argument(
        "--batch-size", "--batch_size", dest="batch_size", type=int, default=64
    )
    parser.add_argument(
        "--num-workers", "--num_workers", dest="num_workers", type=int, default=4
    )
    parser.add_argument(
        "--write-workers",
        "--write_workers",
        "--pool-size",
        "--pool_size",
        dest="write_workers",
        type=int,
        default=8,
        help="Number of concurrent .npy writers",
    )
    parser.add_argument(
        "--device", default="auto", help="Torch device: auto, cpu, cuda, cuda:1, ..."
    )
    parser.add_argument(
        "--max-images",
        "--max_images",
        dest="max_images",
        type=int,
        default=None,
        help="Only process the first N metadata entries (useful for testing)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing feature files"
    )
    parser.add_argument(
        "--save-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also save each normalized model input (enabled by default for compatibility)",
    )
    parser.add_argument(
        "--no-amp", action="store_true", help="Disable CUDA autocast for OpenCLIP/DINOv3"
    )

    parser.add_argument(
        "--prepro",
        choices=["center_crop"],
        default="center_crop",
        help="Shared preprocessing for all models",
    )

    parser.add_argument(
        "--open-clip-model",
        "--open_clip_model",
        dest="open_clip_model",
        choices=OPEN_CLIP_MODELS,
        default="ViT-B-32",
    )
    parser.add_argument(
        "--open-clip-pretrained",
        "--open_clip_pretrained",
        dest="open_clip_pretrained",
        default=None,
        help="OpenCLIP pretrained tag or local checkpoint path",
    )

    parser.add_argument(
        "--dino-model",
        "--dino_model",
        dest="dino_model",
        default=DEFAULT_DINO_MODEL,
        help="Hugging Face DINOv3 model ID or local directory",
    )
    parser.add_argument(
        "--feature-type",
        "--feature_type",
        dest="feature_type",
        choices=DINO_FEATURE_TYPES,
        default="pooled",
    )
    parser.add_argument(
        "--normalize",
        "--dino-normalize",
        "--dino_normalize",
        dest="normalize",
        type=parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="L2-normalize vector DINOv3 features",
    )
    parser.add_argument(
        "--dino-amp-dtype",
        "--dino_amp_dtype",
        dest="dino_amp_dtype",
        choices=["bfloat16", "float16", "none"],
        default="bfloat16",
    )
    parser.add_argument(
        "--model-name",
        "--model_name",
        dest="legacy_model_name",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--target", choices=["style"], default="style", help=argparse.SUPPRESS
    )
    return parser


def normalize_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    args.wikiart_root = args.wikiart_root.expanduser().resolve()
    if args.output_root is not None:
        args.output_root = args.output_root.expanduser().resolve()

    if args.legacy_model_name is not None:
        if args.model == "open_clip":
            if args.legacy_model_name not in OPEN_CLIP_MODELS:
                parser.error(
                    f"invalid OpenCLIP --model_name: {args.legacy_model_name!r}"
                )
            args.open_clip_model = args.legacy_model_name
        elif args.model == "dinov3":
            args.dino_model = args.legacy_model_name
        else:
            parser.error("--model_name is only valid with --model open_clip or dinov3")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.write_workers < 1:
        parser.error("--write-workers must be at least 1")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be at least 1")

    args.device = resolve_device(args.device)


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    normalize_args(parser, args)

    filenames = load_wikiart_filenames(args.wikiart_root, args.max_images)
    print(f"WikiArt root: {args.wikiart_root}")
    print(f"Output root: {args.output_root or 'next to source images'}")
    print(f"Device: {args.device}")

    selected_models = (
        ["vgg16", "open_clip", "dinov3"]
        if args.model == "all"
        else [args.model]
    )
    runners = {
        "vgg16": run_vgg16,
        "open_clip": run_open_clip,
        "dinov3": run_dinov3,
    }
    for model_name in selected_models:
        runners[model_name](filenames, args)


if __name__ == "__main__":
    main()
