# StyleRAG

## 1. Prepare environment
まず、
Docker環境は、特徴抽出・検索用の`stylerag-features`、StyTR-2・MAST用の
`stylerag-style-transfer`、StyleID用の`stylerag-styleid`に分かれています。

```bash
docker build -f Docker/dockerfile -t stylerag-features .
docker build -f Docker/dockerfile.style-transfer -t stylerag-style-transfer .
docker build -f Docker/dockerfile.styleid -t stylerag-styleid .
```

実行するプログラム群を`/workspace`へマウントして起動します。

```bash
docker run --gpus all --rm -it --shm-size=16g \
  -v "[SOURCE_DIR]:/workspace" \
  -v "[CACHE_DIR]:/cache" \
  [IMAGE_NAME]
```

`[SOURCE_DIR]`はプログラム群、`[CACHE_DIR]`はモデルキャッシュの絶対パス、
`[IMAGE_NAME]`は上記のイメージ名です。詳細は[Docker environments](Docker/README.md)を参照してください。


WikiArtをダウンロードして展開します。

```bash
mkdir -p datasets/wikiart
curl -L -C - https://archive.org/download/wikiart-dataset/wikiart.tar.gz \
  -o datasets/wikiart.tar.gz
tar -xzf datasets/wikiart.tar.gz -C datasets/wikiart
```

`save_features.py` は、WikiArtルート直下の `filenames.json` に記載された画像を処理します。
ファイルがない場合は次のコマンドで生成します。

```bash
python - <<'PY'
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

初回実行時に各モデルの重みが自動取得されます。DINOv3で認証が必要な場合は、
モデルの利用条件に同意した上で `HF_TOKEN` を設定してください。

```bash
export HF_TOKEN="YOUR_HUGGING_FACE_TOKEN"
```

## 2. Prepare image features
次に、スタイル画像の特徴マップを保存します。基本の実行形式は次のとおりです。

```bash
python save_features.py \
  --model [MODEL_NAME] \
  --wikiart-root [WIKIART_ROOT] \
  --output-root [OUTPUT_ROOT] \
  --batch-size [BATCH_SIZE] \
  --no-save-images
```

`[MODEL_NAME]` には `vgg16`、`open_clip`、`dinov3`、または3モデルを順番に処理する
`all` を指定します。`[WIKIART_ROOT]` は `filenames.json` があるディレクトリ、
`[OUTPUT_ROOT]` は特徴量の保存先、`[BATCH_SIZE]` は一度に処理する画像数です。

OpenCLIPのモデルは `--open-clip-model [OPENCLIP_MODEL]` で指定します。
`[OPENCLIP_MODEL]` は `ViT-B-32`、`ViT-L-14`、`ViT-H-14` から選択します。

DINOv3では `--dino-model [DINO_MODEL]` と `--feature-type [FEATURE_TYPE]` を指定できます。
`[FEATURE_TYPE]` には `cls`、`mean_patch`、`cls_mean_patch`、`patch`、
`last_hidden` などを指定します。ベクトルをL2正規化する場合は `--normalize true` を追加します。

最初は `--max-images 10` を追加して少数画像で動作確認してください。CUDA out of memoryが
発生した場合は `[BATCH_SIZE]` を小さくします。使用するGPUは `--device cuda:1` のように指定できます。

`--no-save-images` を外すと、前処理済み入力も `*_image.npy` として保存します。
既存の特徴量はスキップされ、再計算する場合は `--overwrite` を追加します。
全オプションは次のコマンドで確認できます。

```bash
python save_features.py --help
```

## 3. StyleRAG

## 4. Evaluation
