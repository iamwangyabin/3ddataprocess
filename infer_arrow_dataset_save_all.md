# Arrow Dataset Batch Inference (Save-All) for Depth Anything 3

This document describes how to run the script [`scripts/infer_arrow_dataset_save_all.py`](scripts/infer_arrow_dataset_save_all.py:1) to perform **batch inference** on a HuggingFace Arrow dataset saved by `datasets.save_to_disk()` and **save all per-image outputs** to disk.

The goal is that you can copy **only this script + this README** to another project and run it after installing Depth Anything 3 via `pip`, without needing to understand Depth Anything 3 internals.

---

## What this script does

Given:

- a dataset saved on disk in **Arrow format** (HuggingFace `datasets`),
- plus two small JSON index files (`mapping.json` and `{split}.json`),

the script will:

1. load images from the Arrow dataset (image bytes in each row),
2. run Depth Anything 3 inference in batches,
3. save **everything per image** (depth, confidence if present, multiple visualizations, an `.npz` bundle),
4. write a `manifest.jsonl` to track where each file went.

It preserves your **original relative path** (e.g. `a/b/c.jpg`) in the output folder structure.

---

## Installation

You only need Python + pip.

### 1) Install Depth Anything 3

If Depth Anything 3 is published as a pip package, install it:

```bash
pip install depth-anything-3
```

If you are using a local wheel or editable install, install that instead.

### 2) Install script dependencies

The script also needs these runtime dependencies (many may already be installed as transitive deps):

```bash
pip install datasets pillow numpy imageio torch
```

Notes:

- `torch` must match your CUDA/CPU environment.
- If you run on GPU, install the CUDA-enabled torch build.

---

## Required dataset layout

Your dataset directory (the value passed to `--data_root`) must contain:

```
DATA_ROOT/
  dataset_info.json, state.json, ...      # created by datasets.save_to_disk()
  mapping.json
  train.json / test.json / ...
```

### 1) `mapping.json`

File: `DATA_ROOT/mapping.json`

A JSON dict mapping **relative path** → **row index** in the Arrow dataset:

```json
{
  "a/b/c.jpg": 123,
  "x/y/z.png": 124
}
```

- Keys should be relative paths (forward slashes recommended).
- Values are integers: the row index you should use to access the arrow dataset row (`dataset[idx]`).

The script performs best-effort normalization (it will also try `./a/b/c.jpg` and some other variants), but ideally keep keys consistent.

### 2) `{split}.json`

File: `DATA_ROOT/{split}.json` where `split` is `train`, `test`, etc.

Supported formats:

#### Format A (recommended): subset → {rel_path: label}

```json
{
  "real": {
    "a/b/c.jpg": 0,
    "a/b/d.jpg": 0
  },
  "fake": {
    "x/y/z.png": 1
  }
}
```

- You select which subset to run with `--subset real` or `--subset fake`.
- Label values can be int/string/anything JSON can store.

#### Format B: subset → [rel_path, rel_path, ...]

```json
{
  "real": ["a/b/c.jpg", "a/b/d.jpg"],
  "fake": ["x/y/z.png"]
}
```

If labels are not provided:
- if `--subset real` → label will be saved as `0`
- if `--subset fake` → label will be saved as `1`
- otherwise label will be `null` in outputs

#### Format C: [rel_path, rel_path, ...]

```json
["a/b/c.jpg", "a/b/d.jpg", "x/y/z.png"]
```

Label inference is the same as Format B.

---

## Arrow dataset row format

Each Arrow dataset row must contain an `image` field.

Supported row `image` types:

- `bytes` or `bytearray` (recommended): raw encoded image bytes (jpg/png/...)
- `{"bytes": bytes}` (dict wrapper)
- `{"path": "/abs/or/rel/path.jpg"}` (path wrapper)
- a `PIL.Image.Image` object
- a `numpy.ndarray` image (H×W×C)

Most commonly (as in your example), `example["image"]` is bytes and is decoded like:

```python
Image.open(io.BytesIO(example["image"])).convert("RGB")
```

---

## Model requirements (`--model_dir`)

`--model_dir` should be a model directory loadable by:

- [`DepthAnything3.from_pretrained()`](src/depth_anything_3/api.py:48)

Depending on your setup, this could be:
- a local directory containing the model files, or
- a HuggingFace Hub repo id (if supported in your environment).

---

## Usage

Basic example:

```bash
python scripts/infer_arrow_dataset_save_all.py \
  --data_root /path/to/DATA_ROOT \
  --split test \
  --subset real \
  --model_dir /path/to/da3-large \
  --device cuda \
  --out_dir /path/to/output \
  --batch_size 8
```

### Common arguments

- `--data_root`: Arrow dataset root directory (`datasets.load_from_disk()` compatible).
- `--split`: JSON split file name without extension (default: `test` → reads `test.json`).
- `--subset`: Subset key inside `{split}.json` (required).
- `--model_dir`: Model directory or identifier for `DepthAnything3.from_pretrained()` (required).
- `--device`: `cuda`, `cpu`, `mps`, etc. (default: `cuda`).
- `--out_dir`: Output directory (required).
- `--batch_size`: Images per inference batch (default: `8`).
- `--process_res`: Processing resolution (default: `504`).
- `--process_res_method`: Resize strategy (default: `upper_bound_resize`).
  - Typical values: `upper_bound_resize`, `upper_bound_crop`, `lower_bound_resize`, `lower_bound_crop`.
- `--quality`: JPEG quality for saved visualizations (default: `95`).
- `--max_images`: Debug: only process the first K images (default: `-1` = all).
- `--no_empty_cache`: If set, do **not** call `torch.cuda.empty_cache()` after each batch.

---

## Outputs

All outputs are written under `--out_dir`.

The script preserves the input relative path.  
Example input `a/b/c.jpg` becomes output stem `a/b/c`.

### 1) Depth (raw)

- `depth_npy/<stem>.npy`
  - `float32` depth map, shape `(H, W)`

### 2) Confidence (if provided by the model)

- `conf_npy/<stem>.npy`
  - `float32`, shape `(H, W)` (typical)
  - If the model does not provide confidence, this file is not created and the manifest field is `null`.

### 3) Original RGB (decoded from Arrow)

- `input_rgb/<stem>.jpg`
  - `uint8` RGB image (original resolution)

### 4) Processed RGB (what model sees after preprocessing)

- `processed_rgb/<stem>.jpg`
  - `uint8` RGB image after resizing/cropping + normalization inversion
  - Resolution matches the saved depth map

### 5) Depth colormap visualization (depth only)

- `depth_vis_only/<stem>.jpg`
  - colored depth visualization

### 6) Concatenated visualization

- `depth_vis_concat/<stem>.jpg`
  - a side-by-side image: `[processed_rgb | depth_vis]`

### 7) Per-image bundle `.npz`

- `per_image_npz/<stem>.npz`

Contains (best effort):

- `rel_path`: string
- `label`: anything JSON-compatible you provided
- `input_rgb`: `(H, W, 3) uint8`
- `processed_rgb`: `(H2, W2, 3) uint8`
- `depth`: `(H2, W2) float32`
- `depth_vis`: `(H2, W2, 3) uint8`
- `orig_hw`: `[H, W] int32`
- `proc_hw`: `[H2, W2] int32`
- `conf`: optional
- `intrinsics`: optional
- `extrinsics`: optional

### 8) Manifest

- `manifest.jsonl`

One JSON record per input image, includes relative paths to all outputs. This is the recommended entrypoint for downstream evaluation/analysis.

---

## Performance tips

- Start with `--batch_size 4` or `8` on GPU. Increase if VRAM allows.
- Use `--max_images 100` for a quick dry-run.
- If you see CUDA OOM, reduce `--batch_size` and/or `--process_res`.

---

## Troubleshooting

### KeyError: cannot resolve mapping index

This happens when `{split}.json` rel_paths do not match `mapping.json` keys.  
Fix by ensuring:

- same relative path strings in both files,
- consistent separators (`/` not `\\`),
- no leading `./` unless consistently used.

### Row has no `image` field

Your Arrow dataset rows must include an `image` field.  
Inspect a row:

```python
from datasets import load_from_disk
ds = load_from_disk("DATA_ROOT")
print(ds[0].keys())
```

### ImportError: depth_anything_3 not found

Ensure Depth Anything 3 is installed in the current environment:

```bash
python -c "import depth_anything_3; print(depth_anything_3.__file__)"
```

---

## Minimal “share with others” checklist

To share this with someone else, provide:

- [`scripts/infer_arrow_dataset_save_all.py`](scripts/infer_arrow_dataset_save_all.py:1)
- [`scripts/infer_arrow_dataset_save_all.md`](scripts/infer_arrow_dataset_save_all.md:1)
- Your dataset folder (`DATA_ROOT/`) containing:
  - HuggingFace arrow dataset files,
  - `mapping.json`,
  - `{split}.json` (e.g. `test.json`)

They should be able to run it after `pip install depth-anything-3` (plus standard deps like `datasets`, `torch`, `pillow`, `imageio`).