#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch inference on a HuggingFace Arrow dataset (load_from_disk) and save *everything* per-image.

This script is designed for datasets packaged like:
- {data_root}/mapping.json : maps (relative path) -> row index in arrow dataset
- {data_root}/{split}.json : either:
    A) dict: {subset_key: {rel_path: label, ...}, ...}
    B) list: [rel_path1, rel_path2, ...]  (label will be inferred from subset if possible)
- Arrow dataset rows contain an image field:
    - bytes (recommended): example["image"] is bytes
    - or dict with "bytes" / "path"
    - or path to image (rare)

Outputs (always tries to save):
- out_dir/depth_npy/<relpath-no-ext>.npy
- out_dir/conf_npy/<relpath-no-ext>.npy (if prediction.conf is available)
- out_dir/input_rgb/<relpath-no-ext>.jpg (original RGB)
- out_dir/processed_rgb/<relpath-no-ext>.jpg (model-processed RGB)
- out_dir/depth_vis_only/<relpath-no-ext>.jpg (colored depth only)
- out_dir/depth_vis_concat/<relpath-no-ext>.jpg (processed_rgb | depth_vis)
- out_dir/per_image_npz/<relpath-no-ext>.npz (bundle: depth/conf/images/meta)
- out_dir/manifest.jsonl (one line per image)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image

import imageio.v2 as imageio
import torch
from datasets import load_from_disk

from depth_anything_3.api import DepthAnything3
from depth_anything_3.utils.visualize import visualize_depth


# -------------------------
# Small utilities
# -------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def stem_from_relpath(rel_path: str) -> str:
    """
    Keep directory structure, remove extension:
      a/b/c.jpg -> a/b/c
    """
    return os.path.splitext(rel_path)[0]


def normalize_relpath(p: str) -> str:
    p = p.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def save_jpg(path: str, arr_u8: np.ndarray, quality: int = 95) -> None:
    ensure_dir(os.path.dirname(path))
    imageio.imwrite(path, arr_u8.astype(np.uint8), quality=quality)


def pil_to_uint8_rgb(pil_img: Image.Image) -> np.ndarray:
    return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def try_label_from_subset(subset: str) -> Any:
    """
    If subset is obviously binary, infer label:
      real -> 0, fake -> 1
    Otherwise return None.
    """
    s = (subset or "").lower()
    if s == "real":
        return 0
    if s == "fake":
        return 1
    return None


# -------------------------
# Dataset helpers
# -------------------------
def load_mapping(data_root: str) -> Dict[str, int]:
    mapping_path = os.path.join(data_root, "mapping.json")
    with open(mapping_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Normalize keys to forward-slash relpaths
    mapping: Dict[str, int] = {}
    for k, v in raw.items():
        kk = normalize_relpath(str(k))
        mapping[kk] = int(v)
    return mapping


def load_items(data_root: str, split: str, subset: str) -> List[Tuple[str, Any]]:
    """
    Returns list of (rel_path, label_any).
    Supports:
      - split.json: {subset: {rel_path: label}}
      - split.json: [rel_path, ...]   (label inferred from subset if possible, else None)
      - split.json: {subset: [rel_path, ...]} (same)
    """
    split_path = os.path.join(data_root, f"{split}.json")
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    inferred = try_label_from_subset(subset)

    # Case A: {subset: {rel_path: label}}
    if isinstance(data, dict):
        if subset not in data:
            # Best effort: if only one key exists, use it.
            if len(data) == 1:
                subset = next(iter(data.keys()))
            else:
                raise KeyError(
                    f"subset='{subset}' not found in {split_path}. Keys={list(data.keys())}"
                )

        sub = data[subset]
        # A1: dict mapping
        if isinstance(sub, dict):
            items = [(normalize_relpath(k), v) for k, v in sub.items()]
            items.sort(key=lambda x: x[0])
            return items

        # A2: list of paths
        if isinstance(sub, list):
            items = [(normalize_relpath(p), inferred) for p in sub]
            items.sort(key=lambda x: x[0])
            return items

        raise TypeError(f"Unsupported {split_path}[{subset}] type: {type(sub)}")

    # Case B: list of paths at top-level
    if isinstance(data, list):
        items = [(normalize_relpath(p), inferred) for p in data]
        items.sort(key=lambda x: x[0])
        return items

    raise TypeError(f"Unsupported {split_path} JSON type: {type(data)}")


def resolve_row_index(mapping: Dict[str, int], data_root: str, rel_path: str) -> int:
    """
    Best-effort resolve mapping key mismatches.
    """
    rel_path = normalize_relpath(rel_path)
    if rel_path in mapping:
        return mapping[rel_path]

    # try with leading './'
    dot = f"./{rel_path}"
    if dot in mapping:
        return mapping[dot]

    # try absolute-ish key (some people store full path in mapping.json)
    full = os.path.join(data_root, rel_path)
    full_norm = normalize_relpath(full)
    if full_norm in mapping:
        return mapping[full_norm]

    # try basename fallback (dangerous but better than dying if unique)
    base = os.path.basename(rel_path)
    candidates = [k for k in mapping.keys() if os.path.basename(k) == base]
    if len(candidates) == 1:
        return mapping[candidates[0]]

    raise KeyError(
        f"Cannot resolve mapping index for rel_path='{rel_path}'. "
        f"Try checking mapping.json keys format."
    )


def decode_example_image(example: Dict[str, Any]) -> Image.Image:
    """
    Read image from an arrow row.
    Supports:
      - bytes
      - {'bytes': bytes}
      - {'path': '...'}
      - PIL.Image
      - numpy array
    """
    if "image" not in example:
        raise KeyError(f"Arrow row has no 'image' field. Keys={list(example.keys())}")

    img = example["image"]

    if isinstance(img, Image.Image):
        return img.convert("RGB")

    if isinstance(img, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(img))).convert("RGB")

    if isinstance(img, dict):
        if "bytes" in img and img["bytes"] is not None:
            return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        if "path" in img and img["path"] is not None:
            return Image.open(img["path"]).convert("RGB")

    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB")

    raise TypeError(f"Unsupported example['image'] type: {type(img)}")


# -------------------------
# Main
# -------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="arrow dataset directory (load_from_disk)")
    ap.add_argument("--split", default="test", help="train/test/...")
    ap.add_argument("--subset", required=True, help="subset key inside split.json")
    ap.add_argument("--model_dir", required=True, help="HF/local model directory")
    ap.add_argument("--device", default="cuda", help="cuda/cpu/mps...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--process_res", type=int, default=504)
    ap.add_argument("--process_res_method", default="upper_bound_resize")
    ap.add_argument("--quality", type=int, default=95, help="jpg quality for saved visuals")
    ap.add_argument("--max_images", type=int, default=-1, help="debug: only run first K images")
    ap.add_argument(
        "--no_empty_cache",
        action="store_true",
        help="do not call torch.cuda.empty_cache() after each batch",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    # Output layout (always save everything we can)
    out_depth_npy = os.path.join(args.out_dir, "depth_npy")
    out_conf_npy = os.path.join(args.out_dir, "conf_npy")
    out_input_rgb = os.path.join(args.out_dir, "input_rgb")
    out_processed_rgb = os.path.join(args.out_dir, "processed_rgb")
    out_depth_vis_only = os.path.join(args.out_dir, "depth_vis_only")
    out_depth_vis_concat = os.path.join(args.out_dir, "depth_vis_concat")
    out_npz = os.path.join(args.out_dir, "per_image_npz")
    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")

    for d in [
        args.out_dir,
        out_depth_npy,
        out_conf_npy,
        out_input_rgb,
        out_processed_rgb,
        out_depth_vis_only,
        out_depth_vis_concat,
        out_npz,
    ]:
        ensure_dir(d)

    # Load dataset + indices
    ds = load_from_disk(args.data_root)
    mapping = load_mapping(args.data_root)
    items = load_items(args.data_root, args.split, args.subset)
    if args.max_images and args.max_images > 0:
        items = items[: args.max_images]

    # Load model
    model = DepthAnything3.from_pretrained(args.model_dir).to(args.device)

    start_all = time.time()
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for b0 in range(0, len(items), args.batch_size):
            batch = items[b0 : b0 + args.batch_size]

            pil_list: List[Image.Image] = []
            rel_paths: List[str] = []
            labels: List[Any] = []
            orig_hw: List[Tuple[int, int]] = []

            for rel_path, label in batch:
                rel_path_norm = normalize_relpath(rel_path)
                row_idx = resolve_row_index(mapping, args.data_root, rel_path_norm)
                ex = ds[row_idx]

                pil_img = decode_example_image(ex)
                w, h = pil_img.size
                orig_hw.append((h, w))

                pil_list.append(pil_img)
                rel_paths.append(rel_path_norm)
                labels.append(label)

            # Inference
            t0 = time.time()
            pred = model.inference(
                image=pil_list,
                process_res=args.process_res,
                process_res_method=args.process_res_method,
                export_dir=None,
            )
            t1 = time.time()

            # Save per image
            for i, rel_path in enumerate(rel_paths):
                stem = stem_from_relpath(rel_path)

                # Original image
                in_rgb = pil_to_uint8_rgb(pil_list[i])
                in_path = os.path.join(out_input_rgb, stem + ".jpg")
                save_jpg(in_path, in_rgb, quality=args.quality)

                # Depth
                depth = pred.depth[i].astype(np.float32)
                depth_path = os.path.join(out_depth_npy, stem + ".npy")
                ensure_dir(os.path.dirname(depth_path))
                np.save(depth_path, depth)

                # Conf (if exists)
                conf = None
                conf_path = None
                if getattr(pred, "conf", None) is not None and pred.conf is not None:
                    try:
                        conf = pred.conf[i].astype(np.float32)
                        conf_path = os.path.join(out_conf_npy, stem + ".npy")
                        ensure_dir(os.path.dirname(conf_path))
                        np.save(conf_path, conf)
                    except Exception:
                        # Keep "save everything" spirit: don't crash on conf shape issues
                        conf = None
                        conf_path = None

                # Processed RGB (API always adds processed_images)
                proc = pred.processed_images[i].astype(np.uint8)
                proc_path = os.path.join(out_processed_rgb, stem + ".jpg")
                save_jpg(proc_path, proc, quality=args.quality)

                # Depth vis only
                dvis = visualize_depth(depth).astype(np.uint8)
                dvis_path = os.path.join(out_depth_vis_only, stem + ".jpg")
                save_jpg(dvis_path, dvis, quality=args.quality)

                # Concat (processed | depth_vis)
                concat = np.concatenate([proc, dvis], axis=1)
                concat_path = os.path.join(out_depth_vis_concat, stem + ".jpg")
                save_jpg(concat_path, concat, quality=args.quality)

                # Per-image NPZ bundle
                npz_path = os.path.join(out_npz, stem + ".npz")
                ensure_dir(os.path.dirname(npz_path))
                save_dict: Dict[str, Any] = {
                    "rel_path": np.array(rel_path),
                    "label": np.array(labels[i], dtype=object),
                    "input_rgb": in_rgb,            # uint8 HWC
                    "processed_rgb": proc,          # uint8 HWC
                    "depth": depth,                 # float32 HW
                    "depth_vis": dvis,              # uint8 HWC
                    "orig_hw": np.array(orig_hw[i], dtype=np.int32),
                    "proc_hw": np.array([depth.shape[0], depth.shape[1]], dtype=np.int32),
                }
                if conf is not None:
                    save_dict["conf"] = conf

                # Intrinsics / extrinsics if available
                if getattr(pred, "intrinsics", None) is not None and pred.intrinsics is not None:
                    try:
                        save_dict["intrinsics"] = pred.intrinsics[i]
                    except Exception:
                        save_dict["intrinsics"] = pred.intrinsics
                if getattr(pred, "extrinsics", None) is not None and pred.extrinsics is not None:
                    try:
                        save_dict["extrinsics"] = pred.extrinsics[i]
                    except Exception:
                        save_dict["extrinsics"] = pred.extrinsics

                np.savez_compressed(npz_path, **save_dict)

                # Manifest (JSONL)
                rec = {
                    "rel_path": rel_path,
                    "label": labels[i],
                    "orig_hw": [int(orig_hw[i][0]), int(orig_hw[i][1])],
                    "proc_hw": [int(depth.shape[0]), int(depth.shape[1])],
                    "input_rgb_jpg": os.path.relpath(in_path, args.out_dir),
                    "processed_rgb_jpg": os.path.relpath(proc_path, args.out_dir),
                    "depth_npy": os.path.relpath(depth_path, args.out_dir),
                    "conf_npy": os.path.relpath(conf_path, args.out_dir) if conf_path else None,
                    "depth_vis_only_jpg": os.path.relpath(dvis_path, args.out_dir),
                    "depth_vis_concat_jpg": os.path.relpath(concat_path, args.out_dir),
                    "per_image_npz": os.path.relpath(npz_path, args.out_dir),
                    "batch_infer_sec": float(t1 - t0),
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if args.device.startswith("cuda") and not args.no_empty_cache:
                torch.cuda.empty_cache()

    dt = time.time() - start_all
    print(f"[DONE] images={len(items)} out_dir={args.out_dir} time_sec={dt:.2f}")
    print(f"[DONE] manifest={manifest_path}")


if __name__ == "__main__":
    main()