# Docker environments

実験群は、用途とPyTorchの互換性に応じて3つの環境に分けています。

- `stylerag-features`: 特徴抽出、検索、可視化
- `stylerag-style-transfer`: StyTR-2、MAST
- `stylerag-styleid`: StyleID、diffusers実装、評価

## Build

リポジトリのルートで実行します。

```bash
docker build -f Docker/dockerfile -t stylerag-features .
docker build -f Docker/dockerfile.style-transfer -t stylerag-style-transfer .
docker build -f Docker/dockerfile.styleid -t stylerag-styleid .
```

## Run

`[SOURCE_DIR]`には実行するプログラム群の絶対パス、`[CACHE_DIR]`にはモデルキャッシュの
絶対パス、`[IMAGE_NAME]`には上記のイメージ名を指定します。

```bash
docker run --gpus all --rm -it --shm-size=16g \
  -v "[SOURCE_DIR]:/workspace" \
  -v "[CACHE_DIR]:/cache" \
  [IMAGE_NAME]
```

Hugging Faceの認証が必要な場合は、ホスト側で`HF_TOKEN`を設定し、実行時に
`-e HF_TOKEN`を追加してください。認証情報はDockerfileへ記載しないでください。
