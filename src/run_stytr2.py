"""Run StyTR-2 without modifying the upstream StyTR-2 source tree."""

from __future__ import print_function

import argparse
from collections import OrderedDict
from pathlib import Path
import sys
from typing import List, Optional, Sequence


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def resolve_model_path(model_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = model_root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError("StyTR-2 weight was not found: {}".format(path))
    return path


def collect_images(single: Optional[Path], directory: Optional[Path], label: str) -> List[Path]:
    if single is not None:
        paths = [resolved(single)]
    else:
        root = resolved(directory)
        if not root.is_dir():
            raise FileNotFoundError("{} directory was not found: {}".format(label, root))
        paths = sorted(
            path.resolve()
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    if not paths:
        raise ValueError("No {} images were found".format(label.lower()))
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Invalid {} image: {}".format(label.lower(), path))
    return paths


def resolve_device(device_name: str, torch):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_name)


def load_state_dict(path: Path, device, torch) -> OrderedDict:
    state_dict = torch.load(str(path), map_location=device)
    if not isinstance(state_dict, dict):
        raise ValueError("Expected a state dictionary in {}".format(path))
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key[7:]: value for key, value in state_dict.items()}
    return OrderedDict(state_dict)


def build_parser() -> argparse.ArgumentParser:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run the upstream StyTR-2 model through a public wrapper."
    )
    content_group = parser.add_mutually_exclusive_group(required=True)
    content_group.add_argument("--content", type=Path)
    content_group.add_argument("--content_dir", "--content-dir", dest="content_dir", type=Path)
    style_group = parser.add_mutually_exclusive_group(required=True)
    style_group.add_argument("--style", type=Path)
    style_group.add_argument("--style_dir", "--style-dir", dest="style_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument(
        "--model-root",
        type=Path,
        default=repository_root / "StyleTransfer" / "StyTR-2",
    )
    parser.add_argument("--vgg", default="experiments/vgg_normalised.pth")
    parser.add_argument("--decoder_path", default="experiments/decoder_iter_160000.pth")
    parser.add_argument("--Trans_path", default="experiments/transformer_iter_160000.pth")
    parser.add_argument("--embedding_path", default="experiments/embedding_iter_160000.pth")
    parser.add_argument("--position_embedding", default="sine", choices=["sine", "learned"])
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.image_size < 1:
        parser.error("--image-size must be at least 1")

    model_root = resolved(args.model_root)
    if not model_root.is_dir():
        parser.error("--model-root is not a directory: {}".format(model_root))
    sys.path.insert(0, str(model_root))

    import torch
    from PIL import Image
    from torch import nn
    from torchvision import transforms
    from torchvision.utils import save_image

    import models.StyTR as StyTR
    import models.transformer as transformer

    device = resolve_device(args.device, torch)
    content_paths = collect_images(args.content, args.content_dir, "Content")
    style_paths = collect_images(args.style, args.style_dir, "Style")
    output_root = resolved(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    vgg_path = resolve_model_path(model_root, args.vgg)
    decoder_path = resolve_model_path(model_root, args.decoder_path)
    transformer_path = resolve_model_path(model_root, args.Trans_path)
    embedding_path = resolve_model_path(model_root, args.embedding_path)

    vgg = StyTR.vgg
    vgg.load_state_dict(torch.load(str(vgg_path), map_location=device))
    vgg = nn.Sequential(*list(vgg.children())[:44])
    decoder = StyTR.decoder
    transformer_module = transformer.Transformer()
    embedding = StyTR.PatchEmbed()

    decoder.load_state_dict(load_state_dict(decoder_path, device, torch))
    transformer_module.load_state_dict(
        load_state_dict(transformer_path, device, torch)
    )
    embedding.load_state_dict(load_state_dict(embedding_path, device, torch))

    network = StyTR.StyTrans(vgg, decoder, embedding, transformer_module, args)
    network.eval().to(device)
    image_transform = transforms.Compose(
        [
            transforms.Resize(args.image_size),
            transforms.CenterCrop(args.image_size),
            transforms.ToTensor(),
        ]
    )

    print("StyTR-2 device: {}".format(device))
    for content_path in content_paths:
        with Image.open(content_path) as image:
            content = image_transform(image.convert("RGB")).unsqueeze(0).to(device)
        for style_path in style_paths:
            with Image.open(style_path) as image:
                style = image_transform(image.convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                result = network(content, style)
                output = result[0] if isinstance(result, (tuple, list)) else result
            output_name = "{}_stylized_{}.jpg".format(
                content_path.stem, style_path.stem
            )
            save_image(output.cpu(), str(output_root / output_name))


if __name__ == "__main__":
    main()
