# StyleRAG

本リポジトリは、論文「画像スタイル変換における特徴量の類似度を用いたスタイル画像検索手法の検討」で提案するStyleRAGの公式実装です。

StyleRAGは、コンテンツ画像と候補スタイル画像の特徴量の類似度に基づいてスタイル画像を検索し、その後、既存の任意スタイル変換モデルで変換する手法です。対象物や構図を保持しやすいスタイル画像を選択することで、変換モデルを再学習することなく、コンテンツ画像の情報を保持しながら画風、色調、質感などを合成します。本リポジトリには、特徴抽出、類似スタイル検索、スタイル変換、評価のためのプログラムが含まれています。

本研究の実験および本実装の動作確認には、次の環境を使用しました。

- OS: Ubuntu 24.04.3 LTS
- CPU: Intel Xeon w9-3575X（44コア、88スレッド）
- GPU: NVIDIA RTX 6000 Ada Generation × 2（VRAM 48 GB／GPU）
- メモリ: 256 GB
- NVIDIAドライバ: 555.58.02
- Docker: 29.1.5

## 1. Prepare environment

はじめに、リポジトリとサブモジュールを取得し、リポジトリのルートへ移動します。

```bash
git clone --recurse-submodules https://github.com/hanebarla/StyleRAG.git
cd StyleRAG
```

通常の`git clone`ですでにリポジトリを取得している場合は、リポジトリのルートで次を実行してください。

```bash
git submodule update --init --recursive
```

これにより、StyleID、MAST、StyTR-2が`StyleTransfer`以下へ取得されます。

次に、実験に必要なコンテナの設定とデータセットの用意をします。

Docker環境は、特徴抽出・検索用の`stylerag-features`、StyTR-2・MAST用の
`stylerag-style-transfer`、StyleID用の`stylerag-styleid`に分かれています。

```bash
docker build -f Docker/dockerfile -t stylerag-features .
docker build -f Docker/dockerfile.style-transfer -t stylerag-style-transfer .
docker build -f Docker/dockerfile.styleid -t stylerag-styleid .
```

実行するプログラム群を`/workspace`へマウントして起動します。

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

`[SOURCE_DIR]`はプログラム群、`[CACHE_DIR]`はモデルキャッシュの絶対パス、
詳細は[Docker environments](Docker/README.md)を参照してください。以降のPythonコマンドに指定するパスは、コンテナ内から参照できるパスを使用します。


WikiArtをダウンロードして展開します。

```bash
mkdir -p datasets/wikiart
curl -L -C - https://archive.org/download/wikiart-dataset/wikiart.tar.gz \
  -o datasets/wikiart.tar.gz
tar -xzf datasets/wikiart.tar.gz -C datasets/wikiart
```

コンテンツ画像には[COCO 2017](https://cocodataset.org/#download)の`train2017`を使用します。取得には、[Ultralytics YOLOv5の`get_coco.sh`](https://github.com/ultralytics/yolov5/blob/master/data/scripts/get_coco.sh)を利用できます。リポジトリのルートで次を実行してください。

```bash
mkdir -p scripts
curl -L https://raw.githubusercontent.com/ultralytics/yolov5/master/data/scripts/get_coco.sh \
  -o scripts/get_coco.sh
(
  cd scripts
  bash get_coco.sh --train
)
```

画像は`datasets/coco/images/train2017`に展開されます。StyleRAGの実行時は、`[CONTENT_ROOT]`にコンテナ内のパス`/workspace/datasets/coco/images/train2017`を指定します。

`save_features.py` は、WikiArtルート直下の `filenames.json` に記載された画像を処理します。
ファイルがない場合は次のコマンドで生成します。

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

初回実行時に各モデルの重みが自動取得されます。DINOv3で認証が必要な場合は、
モデルの利用条件に同意した上で `HF_TOKEN` を設定してください。

```bash
export HF_TOKEN="YOUR_HUGGING_FACE_TOKEN"
```

## 2. Prepare image features
次に、スタイル画像の特徴マップを保存します。基本の実行形式は次のとおりです。

```bash
docker exec -e HF_TOKEN stylerag-features-container python save_features.py \
  --model [MODEL_NAME] \
  --wikiart-root [WIKIART_ROOT] \
  --output-root [STYLE_FEATURE_ROOT] \
  --batch-size [BATCH_SIZE] \
  --no-save-images
```

`[MODEL_NAME]` には `vgg16`、`open_clip`、`dinov3`、または3モデルを順番に処理する
`all` を指定します。`[WIKIART_ROOT]` は `filenames.json` があるディレクトリ、
`[STYLE_FEATURE_ROOT]` はWikiArtの特徴量を保存するディレクトリ、`[BATCH_SIZE]` は一度に処理する画像数です。ここで指定した`[STYLE_FEATURE_ROOT]`は、手順3の`--style-feature-root`にも同じパスを指定します。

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
docker exec stylerag-features-container python save_features.py --help
```

## 3. StyleRAG
そして、実際にStyleRAGを使って検索とスタイル変換画像の生成を行います。

`stylerag-features-container`で、コンテンツ画像の選択、特徴抽出、類似スタイル検索を実行します。

```bash
docker exec -e HF_TOKEN stylerag-features-container python stylerag.py \
  --stage retrieve \
  --content-root [CONTENT_ROOT] \
  --wikiart-root [WIKIART_ROOT] \
  --style-feature-root [STYLE_FEATURE_ROOT] \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --feature-model [MODEL_NAME]
```

`[STYLE_FEATURE_ROOT]`は手順2で作成したWikiArt特徴量の保存先です。`[STYLERAG_OUTPUT_ROOT]`は検索結果、選択画像、コンテンツ特徴量、変換画像を保存するディレクトリであり、`[STYLE_FEATURE_ROOT]`とは別のディレクトリを指定します。手順3の検索処理と各変換モデル、および手順4の評価では、同じ`[STYLERAG_OUTPUT_ROOT]`を使用します。

`[CONTENT_ROOT]`以下からコンテンツ画像をランダムに20枚選び、各画像についてコサイン類似度が
高いスタイル画像を40枚選びます。枚数は`--num-content`と`--top-k`、乱数は`--seed`で変更できます。
`[MODEL_NAME]`には`vgg16`、`open_clip`、`dinov3`を指定します。VGG16の既定層は7です。

`--attribute`を省略した場合は、`filenames.json`に記載されたWikiArt全体から検索します。画家を限定する場合は、次のように実行します。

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

`--attribute`には`artist`、`genre`、`style`のいずれかを指定し、`--attribute-value`には対応する属性名を指定します。例えば、`artist`では`vincent-van-gogh`、`genre`では`landscape`、`style`では`Post_Impressionism`を指定できます。画像ごとの属性は`[WIKIART_ROOT]/wclasses.csv`、属性名は`artist_dict.json`、`genre_dict.json`、`style_dict.json`から読み取ります。辞書が`[WIKIART_ROOT]`にない場合は、`metadata/wikiart`に同梱した辞書を自動的に使用します。別の辞書を使う場合は`--attribute-metadata-root [ATTRIBUTE_METADATA_ROOT]`を追加してください。

属性検索に使用した種類、値、候補画像数は`stylerag_manifest.json`に保存されます。WikiArt全体の検索結果や別属性の検索結果と混在しないよう、検索条件ごとに異なる`[STYLERAG_OUTPUT_ROOT]`を指定してください。

StyTR-2とMASTは`stylerag-style-transfer-container`で実行します。

```bash
docker exec stylerag-style-transfer-container python stylerag.py \
  --stage transfer \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --transfer-model stytr2 mast
```

StyleIDは`stylerag-styleid-container`で実行します。

```bash
docker exec stylerag-styleid-container python stylerag.py \
  --stage transfer \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --transfer-model styleid
```

各モデルの学習済み重みは、`StyleTransfer`以下にある各モデルのREADMEに従って配置してください。
検索順位と類似度は各コンテンツの`retrieval_*.csv`、実行情報は
`stylerag_manifest.json`、変換画像は`jobs/[CONTENT_ID]/generated`へ保存されます。
全オプションは`docker exec stylerag-features-container python stylerag.py --help`で確認できます。

### 評価前の確認

`evaluation.py`を実行する前に、`[STYLERAG_OUTPUT_ROOT]`にコンテンツ画像、検索したスタイル画像、変換結果がそろっていることを確認してください。デフォルト設定では、コンテンツ画像は20枚、各コンテンツ画像に対応するスタイル画像は40枚です。したがって、変換結果は実行したモデルごとに800枚（20 × 40枚）となります。3モデルすべてを実行した場合は合計2,400枚です。

出力先が次の構造になっていれば、評価に必要なファイルが配置されています。

```text
[STYLERAG_OUTPUT_ROOT]/
├── content_list.csv                         # 選択したコンテンツ画像20件
├── stylerag_manifest.json                   # 検索・変換条件
├── features/
│   └── content/
│       └── ...                              # コンテンツ特徴量20件
├── jobs/
│   ├── [CONTENT_ID_01]/
│   │   ├── content/
│   │   │   └── [CONTENT_IMAGE].jpg          # コンテンツ画像1枚
│   │   ├── styles/
│   │   │   └── [RETRIEVAL_ID]/
│   │   │       ├── 001_[STYLE_IMAGE].jpg
│   │   │       ├── ...
│   │   │       └── 040_[STYLE_IMAGE].jpg    # スタイル画像40枚
│   │   ├── retrieval_[RETRIEVAL_ID].csv     # 順位とコサイン類似度40件
│   │   └── generated/
│   │       ├── stytr2/
│   │       │   └── [RETRIEVAL_ID]/
│   │       │       └── ...                  # 変換結果40枚
│   │       ├── mast/
│   │       │   └── [RETRIEVAL_ID]/
│   │       │       └── ...                  # 変換結果40枚
│   │       └── styleid/
│   │           └── [RETRIEVAL_ID]/
│   │               └── ...                  # 変換結果40枚
│   ├── ...
│   └── [CONTENT_ID_20]/
│       └── ...                              # 同じ構造
└── precomputed/
    └── styleid/                             # StyleID実行時のみ
```

`--transfer-model`で実行対象から外したモデルのディレクトリは作成されません。評価する各モデルについて、20個すべての`[CONTENT_ID]`に40枚ずつ変換結果があることを確認してください。

## 4. Evaluation
最後に、コンテンツ画像、スタイル画像、スタイル変換画像から、ArtFID、FID、LPIPS、CFSDを計算します。

`stylerag-styleid-container`で、生成画像を評価します。

```bash
docker exec stylerag-styleid-container python evaluation.py \
  --output-root [STYLERAG_OUTPUT_ROOT] \
  --models auto \
  --metrics artfid fid lpips cfsd
```

`[STYLERAG_OUTPUT_ROOT]`には`stylerag_manifest.json`があるStyleRAG出力先を指定します。
`auto`は生成済みのStyTR-2、MAST、StyleIDを自動検出します。モデルを限定する場合は
`--models stytr2 mast`のように指定します。

初回実行時には、評価に必要な学習済み重みが自動取得されます。
評価時のコンテンツ画像とスタイル画像には、変換時と同じ中央クロップと
512×512へのリサイズを適用します。

評価結果は`[STYLERAG_OUTPUT_ROOT]/evaluation`以下に保存されます。`summary.csv`と
`summary.json`はモデル間の比較、各モデルの`pairs.csv`は評価画像の対応関係、
`metrics.json`はモデル別の評価値です。未生成の画像がある場合は停止します。
完了済みの画像だけを評価する場合は`--allow-missing`を追加します。

全オプションは`docker exec stylerag-styleid-container python evaluation.py --help`で確認できます。
