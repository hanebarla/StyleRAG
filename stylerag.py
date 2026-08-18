"""Retrieve WikiArt styles for content images and run style transfer models.

The retrieval stage selects content images, extracts their features with the
same preprocessing used by :mod:`save_features`, and streams precomputed
WikiArt features to find the top-k cosine neighbours. The transfer stage reads
the generated manifest and runs StyTR-2, MAST, and/or StyleID.
"""

from __future__ import print_function

import argparse
import csv
import hashlib
import heapq
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OPEN_CLIP_MODELS = ("ViT-B-32", "ViT-L-14", "ViT-H-14")
DINO_FEATURE_TYPES = (
    "pooled", "cls", "mean_patch", "max_patch", "cls_mean_patch",
    "cls_max_patch", "register_mean", "cls_register", "patch", "last_hidden",
)
DEFAULT_DINO_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
TRANSFER_MODELS = ("stytr2", "mast", "styleid")
ATTRIBUTE_TYPES = ("artist", "genre", "style")
ATTRIBUTE_DICTIONARY_FILES = {
    "artist": "artist_dict.json",
    "genre": "genre_dict.json",
    "style": "style_dict.json",
}
ATTRIBUTE_TABLE_NAME = "wclasses.csv"
MANIFEST_NAME = "stylerag_manifest.json"


@dataclass(frozen=True)
class FeatureSettings:
    model: str
    layer: int
    open_clip_model: str
    dino_model: str
    dino_feature_type: str
    dino_normalize: bool


@dataclass(frozen=True)
class ContentRecord:
    identifier: str
    source: Path
    relative_path: Path


@dataclass(frozen=True)
class RetrievedStyle:
    source: Path
    relative_path: Path
    similarity: float


def resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def relative_to_root(path: Path, root: Path, label: str) -> Path:
    try:
        return path.relative_to(root)
    except ValueError:
        raise ValueError("{} is outside {}: {}".format(label, root, path))


def safe_name(value: str, fallback: str = "image") -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return name or fallback


def short_hash(value: str, length: int = 10) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def content_identifier(relative_path: Path) -> str:
    return "{}_{}".format(
        safe_name(relative_path.stem), short_hash(relative_path.as_posix(), 8)
    )


def read_image_list(root: Path, list_path: Optional[Path]) -> List[Path]:
    if list_path is None:
        images = sorted(
            path.resolve() for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        images = []
        with list_path.open(newline="", encoding="utf-8-sig") as file:
            for row_index, row in enumerate(csv.reader(file)):
                if not row or not row[0].strip():
                    continue
                value = row[0].strip()
                if row_index == 0 and value.lower() in {
                    "file", "filename", "path", "content",
                }:
                    continue
                candidate = Path(value).expanduser()
                if not candidate.is_absolute():
                    candidate = root / candidate
                candidate = candidate.resolve()
                relative_to_root(candidate, root, "Content image")
                if candidate.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ValueError("Unsupported content image: {}".format(candidate))
                if not candidate.is_file():
                    raise FileNotFoundError("Content image was not found: {}".format(candidate))
                images.append(candidate)

    unique_images = []
    seen = set()
    for image in images:
        if image not in seen:
            seen.add(image)
            unique_images.append(image)
    if not unique_images:
        raise ValueError("No content images were found under {}".format(root))
    return unique_images


def load_style_sources(root: Path) -> List[Path]:
    metadata_path = root / "filenames.json"
    if not metadata_path.is_file():
        raise FileNotFoundError("WikiArt metadata was not found: {}".format(metadata_path))
    with metadata_path.open(encoding="utf-8") as file:
        relative_names = json.load(file)
    if not isinstance(relative_names, list):
        raise ValueError("Expected a JSON list in {}".format(metadata_path))

    sources = []
    for relative_name in relative_names:
        if not isinstance(relative_name, str):
            raise ValueError("Non-string filename in {}".format(metadata_path))
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Unsafe WikiArt filename: {}".format(relative_name))
        if relative_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Unsupported WikiArt image: {}".format(relative_name))
        source = (root / relative_path).resolve()
        if not source.is_file():
            raise FileNotFoundError("WikiArt image was not found: {}".format(source))
        sources.append(source)
    if not sources:
        raise ValueError("No WikiArt images are listed in {}".format(metadata_path))
    return sources


def normalized_attribute_value(value: str) -> str:
    return re.sub(r"[-_\s]+", "-", value.strip().casefold())


def load_attribute_dictionaries(
    metadata_root: Path,
) -> Dict[str, Dict[int, str]]:
    dictionaries = {}
    for attribute_type in ATTRIBUTE_TYPES:
        path = metadata_root / ATTRIBUTE_DICTIONARY_FILES[attribute_type]
        if not path.is_file():
            raise FileNotFoundError(
                "WikiArt {} dictionary was not found: {}".format(
                    attribute_type, path
                )
            )
        with path.open(encoding="utf-8") as file:
            raw_dictionary = json.load(file)
        if not isinstance(raw_dictionary, dict) or not raw_dictionary:
            raise ValueError("Invalid WikiArt attribute dictionary: {}".format(path))

        dictionary = {}
        for raw_label, raw_name in raw_dictionary.items():
            try:
                label = int(raw_label)
            except (TypeError, ValueError):
                raise ValueError("Invalid label {!r} in {}".format(raw_label, path))
            if label < 0 or not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(
                    "Invalid attribute entry {!r}: {!r} in {}".format(
                        raw_label, raw_name, path
                    )
                )
            if label in dictionary:
                raise ValueError("Duplicate label {} in {}".format(label, path))
            dictionary[label] = raw_name.strip()

        expected_labels = list(range(len(dictionary)))
        if sorted(dictionary) != expected_labels:
            raise ValueError(
                "Labels in {} must be contiguous integers starting at 0".format(path)
            )
        dictionaries[attribute_type] = dictionary
    return dictionaries


def resolve_attribute_metadata_root(
    style_root: Path, requested_root: Optional[Path]
) -> Path:
    if requested_root is not None:
        candidates = [requested_root]
    else:
        candidates = [
            style_root,
            Path(__file__).resolve().parent / "metadata" / "wikiart",
        ]

    required = list(ATTRIBUTE_DICTIONARY_FILES.values())
    for candidate in candidates:
        candidate = resolved(candidate)
        if all((candidate / name).is_file() for name in required):
            return candidate
    searched = ", ".join(str(resolved(candidate)) for candidate in candidates)
    raise FileNotFoundError(
        "WikiArt attribute dictionaries ({}) were not found in: {}".format(
            ", ".join(required), searched
        )
    )


def filter_style_sources_by_attribute(
    style_sources: Sequence[Path],
    style_root: Path,
    metadata_root: Path,
    attribute_type: str,
    attribute_value: str,
) -> Tuple[List[Path], Dict[str, object]]:
    dictionaries = load_attribute_dictionaries(metadata_root)
    dictionary = dictionaries[attribute_type]
    exact_matches = [
        (label, name) for label, name in dictionary.items()
        if name == attribute_value
    ]
    matches = exact_matches or [
        (label, name) for label, name in dictionary.items()
        if normalized_attribute_value(name)
        == normalized_attribute_value(attribute_value)
    ]
    if len(matches) != 1:
        examples = ", ".join(sorted(dictionary.values())[:10])
        raise ValueError(
            "Unknown WikiArt {} {!r}. Available examples: {}".format(
                attribute_type, attribute_value, examples
            )
        )
    label, canonical_value = matches[0]

    offset = 0
    for name in ATTRIBUTE_TYPES:
        if name == attribute_type:
            break
        offset += len(dictionaries[name])
    encoded_label = offset + label

    table_path = style_root / ATTRIBUTE_TABLE_NAME
    if not table_path.is_file():
        raise FileNotFoundError(
            "WikiArt attribute table was not found: {}".format(table_path)
        )
    selected_names = set()
    with table_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_columns = {"file", "artist", "genre", "style"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "WikiArt attribute table has invalid columns: {}".format(table_path)
            )
        for row_index, row in enumerate(reader, 2):
            relative_name = (row.get("file") or "").strip()
            try:
                row_label = int((row.get(attribute_type) or "").strip())
            except ValueError:
                raise ValueError(
                    "Invalid {} label on row {} of {}".format(
                        attribute_type, row_index, table_path
                    )
                )
            if row_label != encoded_label:
                continue
            relative_path = Path(relative_name)
            if (
                not relative_name
                or relative_path.is_absolute()
                or ".." in relative_path.parts
            ):
                raise ValueError(
                    "Unsafe WikiArt filename on row {} of {}: {!r}".format(
                        row_index, table_path, relative_name
                    )
                )
            selected_names.add(relative_path.as_posix())

    filtered = [
        source for source in style_sources
        if relative_to_root(source, style_root, "Style image").as_posix()
        in selected_names
    ]
    if not filtered:
        raise ValueError(
            "No WikiArt images matched {}={!r}".format(
                attribute_type, canonical_value
            )
        )
    selection = {
        "mode": "attribute",
        "type": attribute_type,
        "value": canonical_value,
        "label": label,
        "encoded_label": encoded_label,
        "candidate_count": len(filtered),
    }
    return filtered, selection


def choose_contents(
    root: Path, candidates: Sequence[Path], count: int, seed: int
) -> List[ContentRecord]:
    if len(candidates) < count:
        raise ValueError(
            "Requested {} content images, but only {} are available".format(
                count, len(candidates)
            )
        )
    selected = random.Random(seed).sample(list(candidates), count)
    records = []
    for source in selected:
        relative_path = relative_to_root(source, root, "Content image")
        records.append(ContentRecord(
            content_identifier(relative_path), source, relative_path
        ))
    return records


def feature_suffix(settings: FeatureSettings) -> str:
    if settings.model == "vgg16":
        return "_vgg16_center_crop_{}.npy".format(settings.layer)
    if settings.model == "open_clip":
        return "_{}_center_crop_0.npy".format(settings.open_clip_model)
    normalization = "l2norm" if settings.dino_normalize else "raw"
    model_name = settings.dino_model.replace("/", "_")
    return "_{}_{}_{}_0.npy".format(
        model_name, settings.dino_feature_type, normalization
    )


def feature_path(
    image_path: Path,
    image_root: Path,
    feature_root: Optional[Path],
    settings: FeatureSettings,
) -> Path:
    if feature_root is None:
        stem = image_path.with_suffix("")
    else:
        relative_path = relative_to_root(image_path, image_root, "Feature source")
        stem = (feature_root / relative_path).with_suffix("")
    return Path("{}{}".format(stem, feature_suffix(settings)))


def extract_content_features(
    contents: Sequence[ContentRecord],
    content_root: Path,
    content_feature_root: Path,
    settings: FeatureSettings,
    args: argparse.Namespace,
) -> None:
    # Import lazily so transfer-only environments do not need feature packages.
    import save_features

    feature_argv = [
        "--model", settings.model,
        "--wikiart-root", str(content_root),
        "--output-root", str(content_feature_root),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--write-workers", str(args.write_workers),
        "--device", args.device,
        "--no-save-images",
        "--open-clip-model", settings.open_clip_model,
        "--dino-model", settings.dino_model,
        "--feature-type", settings.dino_feature_type,
        "--normalize", str(settings.dino_normalize).lower(),
    ]
    if args.open_clip_pretrained:
        feature_argv.extend(["--open-clip-pretrained", args.open_clip_pretrained])
    if args.no_amp:
        feature_argv.append("--no-amp")
    if args.overwrite_features:
        feature_argv.append("--overwrite")

    parser = save_features.build_parser()
    feature_args = parser.parse_args(feature_argv)
    save_features.normalize_args(parser, feature_args)
    runners = {
        "vgg16": save_features.run_vgg16,
        "open_clip": save_features.run_open_clip,
        "dinov3": save_features.run_dinov3,
    }
    runners[settings.model]([record.source for record in contents], feature_args)


def load_vector(path: Path) -> np.ndarray:
    try:
        array = np.load(str(path), mmap_mode="r", allow_pickle=False)
    except Exception as error:
        raise RuntimeError("Could not load feature {}: {}".format(path, error))
    vector = np.asarray(array, dtype=np.float32).reshape(-1)
    if vector.size == 0:
        raise ValueError("Feature is empty: {}".format(path))
    if not np.isfinite(vector).all():
        raise ValueError("Feature contains NaN or infinity: {}".format(path))
    return vector


def normalized_content_matrix(
    contents: Sequence[ContentRecord],
    content_root: Path,
    content_feature_root: Path,
    settings: FeatureSettings,
) -> np.ndarray:
    vectors = []
    dimension = None
    for record in contents:
        path = feature_path(record.source, content_root, content_feature_root, settings)
        if not path.is_file():
            raise FileNotFoundError("Content feature was not found: {}".format(path))
        vector = load_vector(path)
        if dimension is None:
            dimension = vector.size
        elif vector.size != dimension:
            raise ValueError(
                "Content feature dimension mismatch: {} has {}, expected {}".format(
                    path, vector.size, dimension
                )
            )
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Content feature has zero norm: {}".format(path))
        vectors.append(vector / norm)
    return np.stack(vectors).astype(np.float32, copy=False)


def retrieve_styles(
    contents: Sequence[ContentRecord],
    content_root: Path,
    content_feature_root: Path,
    style_root: Path,
    style_feature_root: Optional[Path],
    style_sources: Sequence[Path],
    settings: FeatureSettings,
    top_k: int,
    batch_size: int,
    allow_missing: bool,
) -> Dict[str, List[RetrievedStyle]]:
    content_matrix = normalized_content_matrix(
        contents, content_root, content_feature_root, settings
    )
    dimension = content_matrix.shape[1]

    style_records = []
    missing = []
    for index, source in enumerate(style_sources):
        relative_path = relative_to_root(source, style_root, "Style image")
        path = feature_path(source, style_root, style_feature_root, settings)
        if path.is_file():
            style_records.append((index, source, relative_path, path))
        else:
            missing.append(path)

    if missing and not allow_missing:
        examples = "\n".join("  {}".format(path) for path in missing[:5])
        raise FileNotFoundError(
            "{} style feature files are missing. Examples:\n{}".format(
                len(missing), examples
            )
        )
    if missing:
        print("Skipping {} styles without features.".format(len(missing)))
    if len(style_records) < top_k:
        raise ValueError("Only {} styles have features; top-k is {}".format(
            len(style_records), top_k
        ))

    heaps = [[] for _ in contents]
    record_by_index = {
        index: (source, relative_path)
        for index, source, relative_path, _path in style_records
    }
    valid_count = 0
    invalid = []

    for start in range(0, len(style_records), batch_size):
        batch_records = style_records[start:start + batch_size]
        batch_vectors = []
        batch_indices = []
        for index, _source, _relative_path, path in batch_records:
            try:
                vector = load_vector(path)
                if vector.size != dimension:
                    raise ValueError("Feature dimension is {}, expected {}".format(
                        vector.size, dimension
                    ))
                norm = float(np.linalg.norm(vector))
                if not np.isfinite(norm) or norm <= 1e-12:
                    raise ValueError("feature has zero norm")
            except (RuntimeError, ValueError) as error:
                if not allow_missing:
                    raise ValueError("Invalid style feature {}: {}".format(path, error))
                invalid.append((path, str(error)))
                continue
            batch_vectors.append(vector / norm)
            batch_indices.append(index)

        if batch_vectors:
            style_matrix = np.stack(batch_vectors).astype(np.float32, copy=False)
            similarities = np.matmul(content_matrix, style_matrix.T)
            for content_index, scores in enumerate(similarities):
                heap = heaps[content_index]
                candidate_count = min(top_k, scores.size)
                if candidate_count == scores.size:
                    candidates = range(scores.size)
                else:
                    candidates = np.argpartition(scores, -candidate_count)[-candidate_count:]
                for batch_index in candidates:
                    style_index = batch_indices[int(batch_index)]
                    candidate = (
                        float(scores[int(batch_index)]), -style_index, style_index
                    )
                    if len(heap) < top_k:
                        heapq.heappush(heap, candidate)
                    elif candidate > heap[0]:
                        heapq.heapreplace(heap, candidate)
            valid_count += len(batch_vectors)

        processed = min(start + batch_size, len(style_records))
        if processed == len(style_records) or processed % 1000 < batch_size:
            print(
                "Retrieved against {}/{} style features".format(
                    processed, len(style_records)
                ),
                end="\r" if processed < len(style_records) else "\n",
                flush=True,
            )

    if invalid:
        print("Skipped {} invalid style features.".format(len(invalid)))
    if valid_count < top_k:
        raise ValueError("Only {} valid styles remain; top-k is {}".format(
            valid_count, top_k
        ))

    results = {}
    for content, heap in zip(contents, heaps):
        retrieved = []
        for similarity, _negative_index, style_index in sorted(heap, reverse=True):
            source, relative_path = record_by_index[style_index]
            retrieved.append(RetrievedStyle(source, relative_path, similarity))
        results[content.identifier] = retrieved
    return results


def stage_image(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        return
    if mode == "copy":
        shutil.copy2(str(source), str(destination))
    else:
        destination.symlink_to(source)


def write_csv(
    path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def relative_manifest_path(path: Path, output_root: Path) -> str:
    return path.relative_to(output_root).as_posix()


def prepare_jobs(
    output_root: Path,
    contents: Sequence[ContentRecord],
    retrieved: Dict[str, List[RetrievedStyle]],
    settings: FeatureSettings,
    style_scope: Dict[str, object],
    args: argparse.Namespace,
) -> Dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_root / "content_list.csv",
        ["file"],
        ([record.relative_path.as_posix()] for record in contents),
    )

    jobs = []
    for content in contents:
        styles = retrieved[content.identifier]
        retrieval_key = "\n".join(style.relative_path.as_posix() for style in styles)
        retrieval_id = short_hash(
            "{}\n{}\n{}".format(
                feature_suffix(settings), content.identifier, retrieval_key
            ),
            12,
        )
        job_root = output_root / "jobs" / content.identifier
        content_dir = job_root / "content"
        content_name = "{}_{}{}".format(
            safe_name(content.source.stem),
            short_hash(content.relative_path.as_posix(), 6),
            content.source.suffix.lower(),
        )
        staged_content = content_dir / content_name
        stage_image(content.source, staged_content, args.input_mode)

        style_dir = job_root / "styles" / retrieval_id
        csv_rows = []
        for rank, style in enumerate(styles, 1):
            style_name = "{:03d}_{}_{}{}".format(
                rank,
                safe_name(style.relative_path.parent.name, "style"),
                short_hash(style.relative_path.as_posix(), 8),
                style.source.suffix.lower(),
            )
            staged_style = style_dir / style_name
            stage_image(style.source, staged_style, args.input_mode)
            csv_rows.append((
                rank,
                style.relative_path.as_posix(),
                "{:.9f}".format(style.similarity),
                relative_manifest_path(staged_style, output_root),
            ))

        retrieval_csv = job_root / "retrieval_{}.csv".format(retrieval_id)
        write_csv(
            retrieval_csv,
            ["rank", "style", "cosine_similarity", "staged_file"],
            csv_rows,
        )
        jobs.append({
            "id": content.identifier,
            "source": content.relative_path.as_posix(),
            "content_file": relative_manifest_path(staged_content, output_root),
            "content_dir": relative_manifest_path(content_dir, output_root),
            "style_dir": relative_manifest_path(style_dir, output_root),
            "retrieval_csv": relative_manifest_path(retrieval_csv, output_root),
            "retrieval_id": retrieval_id,
            "style_count": len(styles),
        })

    manifest = {
        "version": 1,
        "feature": {
            "model": settings.model,
            "layer": settings.layer,
            "open_clip_model": settings.open_clip_model,
            "dino_model": settings.dino_model,
            "dino_feature_type": settings.dino_feature_type,
            "dino_normalize": settings.dino_normalize,
            "preprocessing": "vgg16_center_crop_224_imagenet",
            "similarity": "cosine",
        },
        "selection": {
            "seed": args.seed,
            "num_content": args.num_content,
            "top_k": args.top_k,
            "style_scope": style_scope,
        },
        "jobs": jobs,
    }
    save_manifest(output_root / MANIFEST_NAME, manifest)
    return manifest


def save_manifest(path: Path, manifest: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}".format(path.name), suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.replace(temporary_name, str(path))
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def load_manifest(output_root: Path) -> Dict[str, object]:
    path = output_root / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(
            "Retrieval manifest was not found: {}. Run --stage retrieve first.".format(path)
        )
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("version") != 1 or not isinstance(manifest.get("jobs"), list):
        raise ValueError("Unsupported StyleRAG manifest: {}".format(path))
    return manifest


def selected_transfer_models(values: Sequence[str]) -> List[str]:
    if "all" in values:
        return list(TRANSFER_MODELS)
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def append_optional(command: List[str], flag: str, value: Optional[str]) -> None:
    if value is not None:
        command.extend([flag, value])


def transfer_command(
    model_name: str,
    job: Dict[str, object],
    output_root: Path,
    args: argparse.Namespace,
) -> Tuple[List[str], Path]:
    content_file = output_root / str(job["content_file"])
    content_dir = output_root / str(job["content_dir"])
    style_dir = output_root / str(job["style_dir"])
    output_dir = (
        output_root / "jobs" / str(job["id"]) / "generated" / model_name
        / str(job["retrieval_id"])
    )
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    if model_name == "stytr2":
        model_root = args.stytr2_root
        command = [
            args.python, str(args.stytr2_runner), "--model-root", str(model_root),
            "--content", str(content_file),
            "--style_dir", str(style_dir), "--output", str(output_dir),
        ]
        append_optional(command, "--vgg", args.stytr2_vgg)
        append_optional(command, "--decoder_path", args.stytr2_decoder)
        append_optional(command, "--Trans_path", args.stytr2_transformer)
        append_optional(command, "--embedding_path", args.stytr2_embedding)
        command.extend(shlex.split(args.stytr2_extra_args))
    elif model_name == "mast":
        model_root = args.mast_root
        command = [
            args.python, "test.py", "--content", str(content_file),
            "--style_dir", str(style_dir), "--output", str(output_dir),
        ]
        append_optional(command, "--decoder_path", args.mast_decoder)
        append_optional(command, "--transform_path", args.mast_transform)
        command.extend(shlex.split(args.mast_extra_args))
    else:
        model_root = args.styleid_root
        if args.styleid_precomputed is None:
            precomputed_value = str(output_root / "precomputed" / "styleid")
        elif args.styleid_precomputed == "":
            precomputed_value = ""
        else:
            precomputed_value = str(resolved(Path(args.styleid_precomputed)))
        command = [
            args.python, "run_styleid.py", "--cnt", str(content_dir),
            "--sty", str(style_dir), "--output_path", str(output_dir),
            "--precomputed", precomputed_value,
        ]
        append_optional(command, "--ckpt", args.styleid_checkpoint)
        append_optional(command, "--model_config", args.styleid_config)
        command.extend(shlex.split(args.styleid_extra_args))

    entrypoint = Path(command[1])
    if not entrypoint.is_absolute():
        entrypoint = model_root / entrypoint
    if not entrypoint.is_file():
        raise FileNotFoundError("Model entrypoint was not found: {}".format(entrypoint))
    return command, model_root


def transfer_environment(device: str) -> Dict[str, str]:
    environment = os.environ.copy()
    if device == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    elif device.startswith("cuda:"):
        environment["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    return environment


def run_transfers(
    output_root: Path, manifest: Dict[str, object], args: argparse.Namespace
) -> None:
    models = selected_transfer_models(args.transfer_model)
    environment = transfer_environment(args.device)
    for model_name in models:
        print("Running {} for {} content images".format(model_name, len(manifest["jobs"])))
        for index, job in enumerate(manifest["jobs"], 1):
            command, model_root = transfer_command(model_name, job, output_root, args)
            print("[{}/{}] ({}) {}".format(
                index, len(manifest["jobs"]), model_name, shlex.join(command)
            ))
            if not args.dry_run:
                subprocess.run(
                    command, cwd=str(model_root), env=environment, check=True
                )


def build_parser() -> argparse.ArgumentParser:
    repository_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Retrieve similar WikiArt styles and run style transfer models."
    )
    parser.add_argument(
        "--stage", choices=["retrieve", "transfer", "all"], default="retrieve"
    )
    parser.add_argument("--content-root", type=Path)
    parser.add_argument("--content-list", type=Path, default=None)
    parser.add_argument("--wikiart-root", "--style-root", dest="style_root", type=Path)
    parser.add_argument("--style-feature-root", type=Path, default=None)
    parser.add_argument("--content-feature-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--attribute", dest="attribute_type", choices=ATTRIBUTE_TYPES, default=None
    )
    parser.add_argument("--attribute-value", default=None)
    parser.add_argument("--attribute-metadata-root", type=Path, default=None)
    parser.add_argument("--num-content", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--feature-model", choices=["vgg16", "open_clip", "dinov3"],
        default="vgg16",
    )
    parser.add_argument(
        "--feature-layer", type=int, default=None,
        help="VGG16 layer index (default: 7; other models use 0)",
    )
    parser.add_argument(
        "--open-clip-model", choices=OPEN_CLIP_MODELS, default="ViT-B-32"
    )
    parser.add_argument("--open-clip-pretrained", default=None)
    parser.add_argument("--dino-model", default=DEFAULT_DINO_MODEL)
    parser.add_argument(
        "--dino-feature-type", choices=DINO_FEATURE_TYPES, default="pooled"
    )
    parser.add_argument("--dino-normalize", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--retrieval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--write-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--overwrite-features", action="store_true")
    parser.add_argument("--skip-feature-extraction", action="store_true")
    parser.add_argument("--allow-missing-style-features", action="store_true")
    parser.add_argument("--input-mode", choices=["copy", "symlink"], default="copy")

    parser.add_argument(
        "--transfer-model", nargs="+", choices=list(TRANSFER_MODELS) + ["all"],
        default=["all"],
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--stytr2-root", type=Path,
        default=repository_root / "StyleTransfer" / "StyTR-2",
    )
    parser.add_argument(
        "--stytr2-runner",
        type=Path,
        default=repository_root / "src" / "run_stytr2.py",
    )
    parser.add_argument("--stytr2-vgg", default=None)
    parser.add_argument("--stytr2-decoder", default=None)
    parser.add_argument("--stytr2-transformer", default=None)
    parser.add_argument("--stytr2-embedding", default=None)
    parser.add_argument("--stytr2-extra-args", default="")

    parser.add_argument(
        "--mast-root", type=Path,
        default=repository_root / "StyleTransfer" / "MAST",
    )
    parser.add_argument("--mast-decoder", default="model/decoder_iter_160000.pth")
    parser.add_argument("--mast-transform", default="model/ma_module_iter_160000.pth")
    parser.add_argument("--mast-extra-args", default="")

    parser.add_argument(
        "--styleid-root", type=Path,
        default=repository_root / "StyleTransfer" / "StyleID",
    )
    parser.add_argument("--styleid-checkpoint", default=None)
    parser.add_argument("--styleid-config", default=None)
    parser.add_argument("--styleid-precomputed", default=None)
    parser.add_argument("--styleid-extra-args", default="")
    return parser


def normalize_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> FeatureSettings:
    args.output_root = resolved(args.output_root)
    args.stytr2_root = resolved(args.stytr2_root)
    args.stytr2_runner = resolved(args.stytr2_runner)
    args.mast_root = resolved(args.mast_root)
    args.styleid_root = resolved(args.styleid_root)

    if args.num_content < 1:
        parser.error("--num-content must be at least 1")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if (args.attribute_type is None) != (args.attribute_value is None):
        parser.error("--attribute and --attribute-value must be specified together")
    if args.attribute_value is not None:
        args.attribute_value = args.attribute_value.strip()
        if not args.attribute_value:
            parser.error("--attribute-value must not be empty")
        if args.stage not in {"retrieve", "all"}:
            parser.error("attribute filtering is only available for retrieval")
    if args.attribute_metadata_root is not None:
        args.attribute_metadata_root = resolved(args.attribute_metadata_root)
        if not args.attribute_metadata_root.is_dir():
            parser.error(
                "--attribute-metadata-root is not a directory: {}".format(
                    args.attribute_metadata_root
                )
            )
        if args.attribute_type is None:
            parser.error("--attribute-metadata-root requires --attribute")
    if args.batch_size < 1 or args.retrieval_batch_size < 1:
        parser.error("batch sizes must be at least 1")
    if args.num_workers < 0 or args.write_workers < 1:
        parser.error("invalid worker count")

    if args.stage in {"retrieve", "all"}:
        if args.content_root is None or args.style_root is None:
            parser.error("retrieval requires --content-root and --wikiart-root")
        args.content_root = resolved(args.content_root)
        args.style_root = resolved(args.style_root)
        if not args.content_root.is_dir():
            parser.error("--content-root is not a directory: {}".format(args.content_root))
        if not args.style_root.is_dir():
            parser.error("--wikiart-root is not a directory: {}".format(args.style_root))
        if args.content_list is not None:
            args.content_list = resolved(args.content_list)
            if not args.content_list.is_file():
                parser.error("--content-list was not found: {}".format(args.content_list))
        if args.style_feature_root is not None:
            args.style_feature_root = resolved(args.style_feature_root)
        args.content_feature_root = resolved(
            args.content_feature_root
            if args.content_feature_root is not None
            else args.output_root / "features" / "content"
        )

    layer = args.feature_layer
    if layer is None:
        layer = 7 if args.feature_model == "vgg16" else 0
    if args.feature_model == "vgg16" and not 0 <= layer < 13:
        parser.error("--feature-layer must be between 0 and 12 for VGG16")
    if args.feature_model != "vgg16" and layer != 0:
        parser.error("--feature-layer must be 0 for OpenCLIP and DINOv3")
    return FeatureSettings(
        model=args.feature_model,
        layer=layer,
        open_clip_model=args.open_clip_model,
        dino_model=args.dino_model,
        dino_feature_type=args.dino_feature_type,
        dino_normalize=args.dino_normalize,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = normalize_args(parser, args)

    manifest = None
    if args.stage in {"retrieve", "all"}:
        candidates = read_image_list(args.content_root, args.content_list)
        contents = choose_contents(
            args.content_root, candidates, args.num_content, args.seed
        )
        print("Selected {} content images (seed={}).".format(len(contents), args.seed))

        if not args.skip_feature_extraction:
            extract_content_features(
                contents, args.content_root, args.content_feature_root, settings, args
            )

        style_sources = load_style_sources(args.style_root)
        if args.attribute_type is None:
            style_scope = {
                "mode": "all",
                "candidate_count": len(style_sources),
            }
        else:
            metadata_root = resolve_attribute_metadata_root(
                args.style_root, args.attribute_metadata_root
            )
            style_sources, style_scope = filter_style_sources_by_attribute(
                style_sources,
                args.style_root,
                metadata_root,
                args.attribute_type,
                args.attribute_value,
            )
            print(
                "Restricted WikiArt candidates to {}={!r} ({} images).".format(
                    style_scope["type"],
                    style_scope["value"],
                    style_scope["candidate_count"],
                )
            )
        print("Searching {} WikiArt images with cosine similarity.".format(len(style_sources)))
        retrieved = retrieve_styles(
            contents,
            args.content_root,
            args.content_feature_root,
            args.style_root,
            args.style_feature_root,
            style_sources,
            settings,
            args.top_k,
            args.retrieval_batch_size,
            args.allow_missing_style_features,
        )
        manifest = prepare_jobs(
            args.output_root, contents, retrieved, settings, style_scope, args
        )
        print("Saved retrieval manifest: {}".format(args.output_root / MANIFEST_NAME))

    if args.stage in {"transfer", "all"}:
        if manifest is None:
            manifest = load_manifest(args.output_root)
        run_transfers(args.output_root, manifest, args)


if __name__ == "__main__":
    main()
