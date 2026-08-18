"""Evaluate StyleRAG outputs with the metrics bundled with StyleID."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STYLEID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
TRANSFER_MODELS = ("stytr2", "mast", "styleid")
METRICS = ("artfid", "cfsd", "histogram")
MANIFEST_NAME = "stylerag_manifest.json"
EVALUATION_IMAGE_SIZE = 512
FLOAT_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


@dataclass(frozen=True)
class EvaluationPair:
    pair_id: str
    job_id: str
    rank: int
    content: Path
    style: Path
    generated: Path
    cosine_similarity: float


def resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def safe_relative_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid {} in manifest: {!r}".format(label, value))
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe {} in manifest: {}".format(label, value))
    candidate = Path(os.path.abspath(str(root / relative)))
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError("{} is outside the output root: {}".format(label, value))
    return candidate


def load_manifest(output_root: Path) -> dict:
    path = output_root / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError("StyleRAG manifest was not found: {}".format(path))
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("version") != 1 or not isinstance(manifest.get("jobs"), list):
        raise ValueError("Unsupported StyleRAG manifest: {}".format(path))
    if not manifest["jobs"]:
        raise ValueError("The StyleRAG manifest contains no jobs")
    return manifest


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def expected_generated_stem(model: str, content: Path, style: Path) -> str:
    if model == "styleid":
        content_stem = content.name.split(".", 1)[0]
        style_stem = style.name.split(".", 1)[0]
    else:
        content_stem = content.stem
        style_stem = style.stem
    return "{}_stylized_{}".format(content_stem, style_stem)


def find_generated_image(
    directory: Path, model: str, content: Path, style: Path
) -> Path | None:
    expected_stem = expected_generated_stem(model, content, style)
    matches = [path for path in image_files(directory) if path.stem == expected_stem]
    if len(matches) > 1:
        raise ValueError(
            "Multiple generated images match {} in {}".format(expected_stem, directory)
        )
    return matches[0] if matches else None


def read_retrieval_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError("Retrieval CSV was not found: {}".format(path))
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    required = {"rank", "style", "cosine_similarity", "staged_file"}
    if not rows:
        raise ValueError("Retrieval CSV is empty: {}".format(path))
    if not required.issubset(rows[0]):
        raise ValueError("Retrieval CSV has invalid columns: {}".format(path))
    return rows


def collect_pairs(
    output_root: Path,
    manifest: dict,
    model: str,
    allow_missing: bool,
) -> tuple[list[EvaluationPair], int, list[str]]:
    pairs = []
    missing = []
    expected_count = 0

    for job in manifest["jobs"]:
        job_id = job.get("id")
        if not isinstance(job_id, str) or Path(job_id).name != job_id:
            raise ValueError("Invalid job id in manifest: {!r}".format(job_id))
        retrieval_id = job.get("retrieval_id")
        if not isinstance(retrieval_id, str) or Path(retrieval_id).name != retrieval_id:
            raise ValueError("Invalid retrieval id for job {}".format(job_id))

        content = safe_relative_path(
            output_root, job.get("content_file"), "content_file"
        )
        if not content.is_file():
            raise FileNotFoundError("Content image was not found: {}".format(content))
        retrieval_csv = safe_relative_path(
            output_root, job.get("retrieval_csv"), "retrieval_csv"
        )
        rows = read_retrieval_rows(retrieval_csv)
        generated_dir = (
            output_root
            / "jobs"
            / job_id
            / "generated"
            / model
            / retrieval_id
        )

        for row in rows:
            expected_count += 1
            try:
                rank = int(row["rank"])
                similarity = float(row["cosine_similarity"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Invalid retrieval row in {}: {}".format(retrieval_csv, row)
                ) from error
            style = safe_relative_path(
                output_root, row.get("staged_file"), "staged style file"
            )
            if not style.is_file():
                raise FileNotFoundError("Style image was not found: {}".format(style))
            generated = find_generated_image(generated_dir, model, content, style)
            if generated is None:
                missing.append("{}/rank {} ({})".format(job_id, rank, style.name))
                continue
            pair_id = "{}_{:04d}".format(job_id, rank)
            pairs.append(
                EvaluationPair(
                    pair_id=pair_id,
                    job_id=job_id,
                    rank=rank,
                    content=content,
                    style=style,
                    generated=generated,
                    cosine_similarity=similarity,
                )
            )

    if missing and not allow_missing:
        examples = "\n".join("  {}".format(item) for item in missing[:10])
        raise FileNotFoundError(
            "{} of {} generated images are missing for {}. Examples:\n{}\n"
            "Use --allow-missing to evaluate only completed pairs.".format(
                len(missing), expected_count, model, examples
            )
        )
    if not pairs:
        raise ValueError("No completed generated images were found for {}".format(model))
    return pairs, expected_count, missing


def relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def write_pairs_csv(path: Path, pairs: Sequence[EvaluationPair], root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "pair_id",
                "job_id",
                "rank",
                "cosine_similarity",
                "content",
                "style",
                "generated",
            ]
        )
        for pair in pairs:
            writer.writerow(
                [
                    pair.pair_id,
                    pair.job_id,
                    pair.rank,
                    "{:.9f}".format(pair.cosine_similarity),
                    relative_or_absolute(pair.content, root),
                    relative_or_absolute(pair.style, root),
                    relative_or_absolute(pair.generated, root),
                ]
            )


def center_crop_resize(source: Path, destination: Path) -> None:
    from PIL import Image

    with Image.open(source) as image:
        image = image.convert("RGB")
        width, height = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image = image.resize(
            (EVALUATION_IMAGE_SIZE, EVALUATION_IMAGE_SIZE),
            resample=Image.Resampling.LANCZOS,
        )
        image.save(destination)


def stage_image(
    source: Path,
    directory: Path,
    index: int,
    preprocess: bool,
    cache_root: Path,
    cache: dict[tuple[Path, bool], Path],
) -> None:
    source = source.resolve()
    cache_key = (source, preprocess)
    cached = cache.get(cache_key)
    if cached is None:
        suffix = source.suffix.lower()
        needs_conversion = preprocess or suffix not in STYLEID_EXTENSIONS
        if not needs_conversion:
            from PIL import Image

            with Image.open(source) as image:
                needs_conversion = image.size != (
                    EVALUATION_IMAGE_SIZE, EVALUATION_IMAGE_SIZE
                )
        if needs_conversion:
            cached = cache_root / "image_{:06d}.png".format(len(cache))
            center_crop_resize(source, cached)
        else:
            cached = source
        cache[cache_key] = cached

    destination = directory / "pair_{:06d}{}".format(index, cached.suffix.lower())
    destination.symlink_to(cached)


def stage_pairs(pairs: Sequence[EvaluationPair], root: Path) -> dict[str, Path]:
    directories = {
        "generated": root / "generated",
        "style": root / "style",
        "content": root / "content",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    cache_root = root / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[Path, bool], Path] = {}
    for index, pair in enumerate(pairs):
        stage_image(
            pair.generated, directories["generated"], index, False, cache_root, cache
        )
        stage_image(pair.style, directories["style"], index, True, cache_root, cache)
        stage_image(
            pair.content, directories["content"], index, True, cache_root, cache
        )
    return directories


def configure_device(requested: str) -> str:
    if requested == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    if requested.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = requested.split(":", 1)[1]
        return "cuda"
    if requested == "cuda":
        return "cuda"

    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def import_artfid(evaluation_root: Path):
    module_path = evaluation_root / "eval_artfid.py"
    if not module_path.is_file():
        raise FileNotFoundError(
            "StyleID ArtFID program was not found: {}".format(module_path)
        )
    sys.path.insert(0, str(evaluation_root))
    try:
        module = importlib.import_module("eval_artfid")
    finally:
        sys.path.pop(0)
    loaded_path = Path(module.__file__).resolve()
    if loaded_path != module_path.resolve():
        raise ImportError(
            "Unexpected eval_artfid module was loaded: {}".format(loaded_path)
        )
    return module


def as_float(value: object) -> float:
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def compute_artfid_metrics(
    module, directories: dict[str, Path], args: argparse.Namespace
) -> dict[str, float]:
    generated = str(directories["generated"])
    style = str(directories["style"])
    content = str(directories["content"])
    if args.artfid_mode == "art_fid":
        artfid, fid, content_distance, gray_content_distance = (
            module.compute_art_fid(
                generated,
                style,
                content,
                args.batch_size,
                args.metric_device,
                args.artfid_mode,
                args.content_metric,
                args.num_workers,
            )
        )
    else:
        fid = module.compute_fid_infinity(
            generated,
            style,
            args.batch_size,
            args.metric_device,
            num_workers=args.num_workers,
        )
        content_distance = module.compute_content_distance(
            generated, content, args.batch_size, args.content_metric,
            args.metric_device, args.num_workers,
        )
        gray_content_distance = module.compute_content_distance(
            generated, content, args.batch_size, args.content_metric,
            args.metric_device, args.num_workers, gray=True,
        )
        artfid = (as_float(content_distance) + 1.0) * (as_float(fid) + 1.0)
    return {
        "art_fid": as_float(artfid),
        "fid": as_float(fid),
        "content_distance": as_float(content_distance),
        "gray_content_distance": as_float(gray_content_distance),
    }


def compute_cfsd_metric(
    module, directories: dict[str, Path], args: argparse.Namespace
) -> float:
    value = module.compute_cfsd(
        str(directories["generated"]),
        str(directories["content"]),
        args.batch_size,
        args.metric_device,
        args.num_workers,
    )
    return as_float(value)


def compute_histogram_metric(
    evaluation_root: Path,
    directories: dict[str, Path],
    args: argparse.Namespace,
) -> float:
    script = evaluation_root / "eval_histogan.py"
    if not script.is_file():
        raise FileNotFoundError(
            "StyleID histogram program was not found: {}".format(script)
        )
    command = [
        args.python,
        str(script),
        "--tar",
        str(directories["generated"]),
        "--sty",
        str(directories["style"]),
    ]
    completed = subprocess.run(
        command,
        cwd=str(evaluation_root),
        env=os.environ.copy(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    print(completed.stdout, end="")
    match = re.search(
        r"color matching loss:\s*({})".format(FLOAT_PATTERN.pattern),
        completed.stdout,
    )
    if match is None:
        raise RuntimeError("Could not parse histogram loss from eval_histogan.py")
    return float(match.group(1))


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}".format(path.name), suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.replace(temporary_name, str(path))
        path.chmod(0o644)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def requested_models(
    values: Sequence[str], output_root: Path, manifest: dict
) -> list[str]:
    if "auto" not in values:
        result = []
        for value in values:
            if value not in result:
                result.append(value)
        return result

    detected = []
    for model in TRANSFER_MODELS:
        for job in manifest["jobs"]:
            job_id = job.get("id")
            retrieval_id = job.get("retrieval_id")
            directory = (
                output_root
                / "jobs"
                / str(job_id)
                / "generated"
                / model
                / str(retrieval_id)
            )
            if image_files(directory):
                detected.append(model)
                break
    if not detected:
        raise ValueError("No generated StyleRAG images were found")
    return detected


def evaluate_model(
    model: str,
    output_root: Path,
    evaluation_root: Path,
    results_root: Path,
    manifest: dict,
    args: argparse.Namespace,
) -> dict[str, object]:
    pairs, expected_count, missing = collect_pairs(
        output_root, manifest, model, args.allow_missing
    )
    model_root = results_root / model
    write_pairs_csv(model_root / "pairs.csv", pairs, output_root)
    print("[{}] completed pairs: {}/{}".format(model, len(pairs), expected_count))

    result: dict[str, object] = {
        "model": model,
        "pair_count": len(pairs),
        "expected_pair_count": expected_count,
        "missing_pair_count": len(missing),
        "artfid_mode": args.artfid_mode,
        "content_metric": args.content_metric,
        "device": args.metric_device,
    }
    results_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".{}_pairs_".format(model), dir=str(results_root)
    ) as temporary_directory:
        directories = stage_pairs(pairs, Path(temporary_directory))
        artfid_module = None
        if "artfid" in args.metrics or "cfsd" in args.metrics:
            artfid_module = import_artfid(evaluation_root)
        if "artfid" in args.metrics:
            result.update(compute_artfid_metrics(artfid_module, directories, args))
        if "cfsd" in args.metrics:
            result["cfsd"] = compute_cfsd_metric(artfid_module, directories, args)
        if "histogram" in args.metrics:
            result["histogram_loss"] = compute_histogram_metric(
                evaluation_root, directories, args
            )

    atomic_write_json(model_root / "metrics.json", result)
    return result


def write_summary_csv(path: Path, results: Iterable[dict[str, object]]) -> None:
    rows = list(results)
    metric_columns = [
        "art_fid",
        "fid",
        "content_distance",
        "gray_content_distance",
        "cfsd",
        "histogram_loss",
    ]
    columns = [
        "model",
        "pair_count",
        "expected_pair_count",
        "missing_pair_count",
        "artfid_mode",
        "content_metric",
        "device",
    ] + metric_columns
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    repository_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evaluate StyleRAG-generated images with StyleID metrics."
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["auto"] + list(TRANSFER_MODELS),
        default=["auto"],
    )
    parser.add_argument(
        "--metrics", nargs="+", choices=METRICS, default=list(METRICS)
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--content-metric",
        choices=["lpips", "vgg", "alexnet"],
        default="lpips",
    )
    parser.add_argument(
        "--artfid-mode", choices=["art_fid", "art_fid_inf"], default="art_fid"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=repository_root / "StyleTransfer" / "StyleID" / "evaluation",
    )
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    return parser


def normalize_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    args.output_root = resolved(args.output_root)
    args.evaluation_root = resolved(args.evaluation_root)
    args.results_root = resolved(
        args.results_root
        if args.results_root is not None
        else args.output_root / "evaluation"
    )
    if not args.output_root.is_dir():
        parser.error("--output-root is not a directory: {}".format(args.output_root))
    if not args.evaluation_root.is_dir():
        parser.error(
            "--evaluation-root is not a directory: {}".format(args.evaluation_root)
        )
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if "auto" in args.models and len(args.models) != 1:
        parser.error("--models auto cannot be combined with explicit model names")
    args.metric_device = configure_device(args.device)


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    normalize_args(parser, args)
    manifest = load_manifest(args.output_root)
    models = requested_models(args.models, args.output_root, manifest)
    print("Models: {}".format(", ".join(models)))
    print("Metrics: {}".format(", ".join(args.metrics)))

    results = []
    for model in models:
        results.append(
            evaluate_model(
                model,
                args.output_root,
                args.evaluation_root,
                args.results_root,
                manifest,
                args,
            )
        )

    summary = {
        "feature": manifest.get("feature", {}),
        "selection": manifest.get("selection", {}),
        "metrics": list(args.metrics),
        "results": results,
    }
    atomic_write_json(args.results_root / "summary.json", summary)
    write_summary_csv(args.results_root / "summary.csv", results)
    print("Saved evaluation results: {}".format(args.results_root))


if __name__ == "__main__":
    main()
