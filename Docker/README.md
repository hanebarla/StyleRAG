# Docker environments

The experiments use three environments, separated by purpose and PyTorch compatibility.

- `stylerag-features`: feature extraction, retrieval, and visualization
- `stylerag-style-transfer`: StyTr<sup>2</sup> and MAST
- `stylerag-styleid`: StyleID, its diffusers implementation, and evaluation

## Build

Run these commands from the repository root.

```bash
docker build -f Docker/dockerfile -t stylerag-features .
docker build -f Docker/dockerfile.style-transfer -t stylerag-style-transfer .
docker build -f Docker/dockerfile.styleid -t stylerag-styleid .
```

## Run

Set `[SOURCE_DIR]` to the absolute path to the repository, `[CACHE_DIR]` to the
absolute path to the model cache, and `[IMAGE_NAME]` to one of the image names
listed above.

```bash
docker run --gpus all --rm -it --shm-size=16g \
  -v "[SOURCE_DIR]:/workspace" \
  -v "[CACHE_DIR]:/cache" \
  [IMAGE_NAME]
```

If Hugging Face authentication is required, set `HF_TOKEN` on the host and add
`-e HF_TOKEN` when starting the container. Do not include credentials in a
Dockerfile.
