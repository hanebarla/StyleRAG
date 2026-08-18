# StyleRAG

This repository is the official implementation of StyleRAG, proposed in the paper "[TITLE PLACEHOLDER]"

StyleRAG retrieves style images based on feature similarity between a content image and candidate style images, then applies an existing arbitrary style transfer model. By selecting style images that are more likely to preserve objects and composition, StyleRAG synthesizes visual characteristics such as artistic style, color, and texture while retaining information from the content image, without retraining the style transfer model. This repository includes programs for feature extraction, similar-style retrieval, style transfer, and evaluation.

The experiments in this study and the verification of this implementation were conducted in the following environment:

- OS: Ubuntu 24.04.3 LTS
- CPU: Intel Xeon w9-3575X (44 cores, 88 threads)
- GPU: 2 × NVIDIA RTX 6000 Ada Generation (48 GB VRAM per GPU)
- Memory: 256 GB
- NVIDIA driver: 555.58.02
- Docker: 29.1.5

## 1. Prepare environment

First, clone the repository with its submodules and move to the repository root.

```bash
git clone --recurse-submodules https://github.com/hanebarla/StyleRAG.git
cd StyleRAG
```

If you have already cloned the repository with a regular `git clone`, run the following command from the repository root:

```bash
git submodule update --init --recursive
```

This downloads StyleID, MAST, and StyTr<sup>2</sup> under `StyleTransfer`.

Next, configure the containers and prepare the datasets required for the experiments.

The Docker environments are separated into `stylerag-features` for feature extraction and retrieval, `stylerag-style-transfer` for StyTr<sup>2</sup> and MAST, and `stylerag-styleid` for StyleID.

```bash
docker build -f Docker/dockerfile -t stylerag-features .
docker build -f Docker/dockerfile.style-transfer -t stylerag-style-transfer .
docker build -f Docker/dockerfile.styleid -t stylerag-styleid .
```

Start the containers by mounting the repository at `/workspace`.

```bash
docker run --gpus all --rm -dit --name stylerag-features-container --shm-size=16g \
  -v "[SOURCE_DIR]:/workspace" \
  -v "[CACHE_DIR]:/cache" \
  stylerag-features

docker run --gpus all --rm -dit --name stylerag-style-transfer-container --shm-size=16g \
  -v "[SOURCE_DIR]:/workspace" \
  -v "[CACHE_DIR]:/cache" \
  stylerag-style-transfer

docker run --gpus all --rm -dit --name stylerag-styleid-container --shm-size=16g \
  -v "[SOURCE_DIR]:/workspace" \
  -v "[CACHE_DIR]:/cache" \
  stylerag-styleid
```

`[SOURCE_DIR]` is the absolute path to the repository, and `[CACHE_DIR]` is the absolute path to the model cache. See [Docker environments](Docker/README.md) for details. All paths passed to the Python commands below must be accessible from inside the corresponding container.

Download and extract WikiArt.

```bash
mkdir -p datasets/wikiart
curl -L -C - https://archive.org/download/wikiart-dataset/wikiart.tar.gz \
  -o datasets/wikiart.tar.gz
tar -xzf datasets/wikiart.tar.gz -C datasets/wikiart
```

The content images are taken from `train2017` in [COCO 2017](https://cocodataset.org/#download). You can download them with [`get_coco.sh` from Ultralytics YOLOv5](https://github.com/ultralytics/yolov5/blob/master/data/scripts/get_coco.sh). Run the following commands from the repository root:

```bash
mkdir -p scripts
curl -L https://raw.githubusercontent.com/ultralytics/yolov5/master/data/scripts/get_coco.sh \
  -o scripts/get_coco.sh
(
  cd scripts
  bash get_coco.sh --train
)
```

The images are extracted to `datasets/coco/images/train2017`. When running StyleRAG, specify the in-container path `/workspace/datasets/coco/images/train2017` as `[CONTENT_ROOT]`.

`save_features.py` processes the images listed in `filenames.json` at the WikiArt root. If this file is missing, generate it with the following command:

```bash
docker exec -i stylerag-features-container python - <<'PY'
import json
from pathlib import Path

root = Path("datasets/wikiart")
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
files = sorted(
    p.relative_to(root).as_posix()
    for p in root.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
)
if not files:
    raise RuntimeError(f"No images were found under {root}")
(root / "filenames.json").write_text(json.dumps(files, indent=2) + "\n")
print(f"Found {len(files)} images")
PY
```

The weights for each model are downloaded automatically on the first run. If DINOv3 requires authentication, accept the model's terms of use and set `HF_TOKEN`.

```bash
export HF_TOKEN="YOUR_HUGGING_FACE_TOKEN"
```

## 2. Prepare image features

Next, save the feature maps of the style images. The basic command is as follows:

```bash
docker exec -e HF_TOKEN stylerag-features-container python save_features.py \
  --model [MODEL_NAME] \
  --wikiart-root [WIKIART_ROOT] \
  --output-root [STYLE_FEATURE_ROOT] \
  --batch-size [BATCH_SIZE] \
  --no-save-images
```

For `[MODEL_NAME]`, specify `vgg16`, `open_clip`, `dinov3`, or `all` to process all three models sequentially. `[WIKIART_ROOT]` is the directory containing `filenames.json`, `[STYLE_FEATURE_ROOT]` is the directory where WikiArt features are saved, and `[BATCH_SIZE]` is the number of images processed at once. The same `[STYLE_FEATURE_ROOT]` specified here must be passed to `--style-feature-root` in step 3.

Select the OpenCLIP model with `--open-clip-model [OPENCLIP_MODEL]`. Choose `[OPENCLIP_MODEL]` from `ViT-B-32`, `ViT-L-14`, and `ViT-H-14`.

For DINOv3, you can specify `--dino-model [DINO_MODEL]` and `--feature-type [FEATURE_TYPE]`. Available `[FEATURE_TYPE]` values include `cls`, `mean_patch`, `cls_mean_patch`, `patch`, and `last_hidden`. Add `--normalize true` to apply L2 normalization to vector features.

For the first run, add `--max-images 10` to verify the setup with a small number of images. If CUDA runs out of memory, reduce `[BATCH_SIZE]`. You can select a GPU with an option such as `--device cuda:1`.

Remove `--no-save-images` to also save the preprocessed inputs as `*_image.npy`. Existing features are skipped; add `--overwrite` to recompute them. Display all options with the following command:

```bash
docker exec stylerag-features-container python save_features.py --help
```

## 3. StyleRAG

Next, use StyleRAG to retrieve style images and generate stylized images.

Run content image selection, feature extraction, and similar-style retrieval in `stylerag-features-container`.

```bash
docker exec -e HF_TOKEN stylerag-features-container python stylerag.py \
  --stage retrieve \
  --content-root [CONTENT_ROOT] \
  --wikiart-root [WIKIART_ROOT] \
  --style-feature-root [STYLE_FEATURE_ROOT] \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --feature-model [MODEL_NAME]
```

`[STYLE_FEATURE_ROOT]` is the directory containing the WikiArt features created in step 2. `[STYLERAG_OUTPUT_ROOT]` is the directory where retrieval results, selected images, content features, and stylized images are saved; it must be different from `[STYLE_FEATURE_ROOT]`. Use the same `[STYLERAG_OUTPUT_ROOT]` for retrieval and every transfer model in step 3, as well as for evaluation in step 4.

StyleRAG randomly selects 20 content images from `[CONTENT_ROOT]` and retrieves the 40 style images with the highest cosine similarity for each content image. Change these counts with `--num-content` and `--top-k`, and change the random seed with `--seed`. Specify `vgg16`, `open_clip`, or `dinov3` for `[MODEL_NAME]`. The default VGG16 layer is 7.

When `--attribute` is omitted, retrieval searches all WikiArt images listed in `filenames.json`. To restrict the search to an artist, run the following command:

```bash
docker exec -e HF_TOKEN stylerag-features-container python stylerag.py \
  --stage retrieve \
  --content-root [CONTENT_ROOT] \
  --wikiart-root [WIKIART_ROOT] \
  --style-feature-root [STYLE_FEATURE_ROOT] \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --feature-model [MODEL_NAME] \
  --attribute artist \
  --attribute-value vincent-van-gogh
```

Set `--attribute` to `artist`, `genre`, or `style`, and set `--attribute-value` to a corresponding attribute name. For example, you can specify `vincent-van-gogh` for `artist`, `landscape` for `genre`, or `Post_Impressionism` for `style`. Per-image attributes are read from `[WIKIART_ROOT]/wclasses.csv`, while attribute names are read from `artist_dict.json`, `genre_dict.json`, and `style_dict.json`. If the dictionaries are not present under `[WIKIART_ROOT]`, the bundled dictionaries in `metadata/wikiart` are used automatically. To use different dictionaries, add `--attribute-metadata-root [ATTRIBUTE_METADATA_ROOT]`.

The attribute type, value, and number of candidate images used for retrieval are recorded in `stylerag_manifest.json`. Use a different `[STYLERAG_OUTPUT_ROOT]` for each retrieval condition so that results from the full WikiArt dataset and different attributes are not mixed.

Run StyTr<sup>2</sup> and MAST in `stylerag-style-transfer-container`.

```bash
docker exec stylerag-style-transfer-container python stylerag.py \
  --stage transfer \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --transfer-model stytr2 mast
```

Run StyleID in `stylerag-styleid-container`.

```bash
docker exec stylerag-styleid-container python stylerag.py \
  --stage transfer \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --transfer-model styleid
```

Place the pretrained weights for each model according to the README for that model under `StyleTransfer`. Retrieval ranks and similarities are saved in each content image's `retrieval_*.csv`, execution information is saved in `stylerag_manifest.json`, and stylized images are saved under `jobs/[CONTENT_ID]/generated`. Display all options with `docker exec stylerag-features-container python stylerag.py --help`.

### Check before evaluation

Before running `evaluation.py`, verify that `[STYLERAG_OUTPUT_ROOT]` contains the content images, retrieved style images, and stylized images. By default, there are 20 content images and 40 style images for each content image. Therefore, each transfer model produces 800 images (20 × 40). Running all three models produces 2,400 images in total.

The files required for evaluation are available when the output directory has the following structure:

```text
[STYLERAG_OUTPUT_ROOT]/
├── content_list.csv                         # 20 selected content images
├── stylerag_manifest.json                   # Retrieval and transfer settings
├── features/
│   └── content/
│       └── ...                              # Features for 20 content images
├── jobs/
│   ├── [CONTENT_ID_01]/
│   │   ├── content/
│   │   │   └── [CONTENT_IMAGE].jpg          # One content image
│   │   ├── styles/
│   │   │   └── [RETRIEVAL_ID]/
│   │   │       ├── 001_[STYLE_IMAGE].jpg
│   │   │       ├── ...
│   │   │       └── 040_[STYLE_IMAGE].jpg    # 40 style images
│   │   ├── retrieval_[RETRIEVAL_ID].csv     # 40 ranks and cosine similarities
│   │   └── generated/
│   │       ├── stytr2/
│   │       │   └── [RETRIEVAL_ID]/
│   │       │       └── ...                  # 40 stylized images
│   │       ├── mast/
│   │       │   └── [RETRIEVAL_ID]/
│   │       │       └── ...                  # 40 stylized images
│   │       └── styleid/
│   │           └── [RETRIEVAL_ID]/
│   │               └── ...                  # 40 stylized images
│   ├── ...
│   └── [CONTENT_ID_20]/
│       └── ...                              # Same structure
└── precomputed/
    └── styleid/                             # Only when running StyleID
```

Directories for models excluded with `--transfer-model` are not created. For every model you plan to evaluate, verify that each of the 20 `[CONTENT_ID]` directories contains 40 stylized images.

## 4. Evaluation

Finally, calculate ArtFID, FID, LPIPS, and CFSD from the content images, style images, and stylized images.

Evaluate the generated images in `stylerag-styleid-container`.

```bash
docker exec stylerag-styleid-container python evaluation.py \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --models auto \
  --metrics artfid fid lpips cfsd
```

Set `[STYLERAG_OUTPUT_ROOT]` to the StyleRAG output directory containing `stylerag_manifest.json`. `auto` automatically detects generated results from StyTr<sup>2</sup>, MAST, and StyleID. To evaluate specific models, use an option such as `--models stytr2 mast`.

The pretrained weights required for evaluation are downloaded automatically on the first run. During evaluation, the same center crop used for transfer is applied to the content and style images, followed by resizing to 512 × 512.

Evaluation results are saved under `[STYLERAG_OUTPUT_ROOT]/evaluation`. `summary.csv` and `summary.json` compare models, `pairs.csv` records the image pairs evaluated for each model, and `metrics.json` contains the metric values for each model. Evaluation stops if any generated images are missing. Add `--allow-missing` to evaluate only completed pairs.

Display all options with `docker exec stylerag-styleid-container python evaluation.py --help`.
