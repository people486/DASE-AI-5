"""Extract fixed, unit-length CLIP embeddings once, without label fitting.

All views use the same frozen pretrained encoder. Cache reuse requires matching
source bytes, preprocessing and model revision; no labels enter the encoder.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image, ImageOps
import torch

from data import clean_text, read_rows, read_text_with_encoding

MODEL_ID = "openai/clip-vit-base-patch32"
# Immutable official Hugging Face revision, resolved on 2026-12-24.
DEFAULT_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def source_manifest(root: Path, ids: list[str]) -> dict:
    """A byte fingerprint invalidates caches after data changes."""
    digest = hashlib.sha256()
    total_bytes = 0
    for name in ["train.txt", "test_without_label.txt"]:
        raw = (root / name).read_bytes()
        digest.update(name.encode())
        digest.update(raw)
        total_bytes += len(raw)
    for guid in ids:
        for extension in ("txt", "jpg"):
            path = root / "data" / f"{guid}.{extension}"
            raw = path.read_bytes()
            digest.update(f"{guid}.{extension}".encode())
            digest.update(raw)
            total_bytes += len(raw)
    return {"sha256": digest.hexdigest(), "bytes": total_bytes, "pairs": len(ids)}


def resolve_revision(revision: str, cache: Path) -> str:
    """Resolve main once and store its commit; offline reuse uses that commit."""
    revision_file = cache / "clip_revision.txt"
    if revision != "main":
        return revision
    if revision_file.exists():
        value = revision_file.read_text("utf-8").strip()
        if len(value) == 40 and all(c in "0123456789abcdef" for c in value):
            return value
    from huggingface_hub import HfApi
    value = HfApi().model_info(MODEL_ID, revision=revision).sha
    if not value:
        raise RuntimeError("Could not resolve an immutable CLIP revision")
    cache.mkdir(parents=True, exist_ok=True)
    revision_file.write_text(value + "\n", encoding="utf-8")
    return value


def extract(args: argparse.Namespace) -> Path:
    started = time.perf_counter()
    root = args.data_dir.resolve()
    output = args.output.resolve()
    cache = args.cache_dir.resolve()
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    train = read_rows(root / "train.txt")
    test = read_rows(root / "test_without_label.txt")
    if any(row["tag"] == "null" for row in train):
        raise ValueError("Training labels may not be null")
    if any(row["tag"] != "null" for row in test):
        raise ValueError("Test input must contain null labels")
    if set(row["guid"] for row in train) & set(row["guid"] for row in test):
        raise ValueError("Training and test IDs overlap")
    ids = [row["guid"] for row in train + test]
    manifest = source_manifest(root, ids)
    revision = resolve_revision(args.revision, cache)
    recipe = {
        "model": MODEL_ID, "revision": revision, "source": manifest,
        "views": ["text", "image", "text_raw", "image_flip"],
        "cleaning": "html.unescape; remove URL and @username; keep hashtag word; normalize whitespace; preserve emoji",
        "text_max_length": 77,
        "image_preprocessing": "official CLIP RGB resize(short side=224,bicubic), center crop 224, normalize; flip before processor",
    }
    metadata_path = output.with_suffix(".json")
    if output.exists() and metadata_path.exists() and not args.overwrite:
        old = json.loads(metadata_path.read_text("utf-8"))
        if old.get("recipe") != recipe:
            raise ValueError("Feature cache has a different source/model/recipe; use --overwrite")
        with np.load(output) as values:
            if values["ids"].tolist() != ids:
                raise ValueError("Cached feature IDs differ")
            for view in recipe["views"]:
                matrix = values[view]
                if matrix.shape != (len(ids), 512) or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid cached view {view}")
        print(f"Verified existing features: {output}", flush=True)
        return output
    import transformers
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast
    print(f"Loading {MODEL_ID}@{revision}", flush=True)
    pretrained = {"revision": revision, "cache_dir": str(cache / "hub")}
    processor = CLIPImageProcessor.from_pretrained(MODEL_ID, **pretrained)
    tokenizer = CLIPTokenizerFast.from_pretrained(MODEL_ID, **pretrained)
    model = CLIPModel.from_pretrained(MODEL_ID, **pretrained)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.eval().requires_grad_(False).to(device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    texts, encodings = [], Counter()
    for guid in ids:
        text, encoding = read_text_with_encoding(root / "data" / f"{guid}.txt")
        texts.append(text)
        encodings[encoding] += 1
    cleaned = [clean_text(text) for text in texts]
    truncation = {}
    for name, strings in [("text", cleaned), ("text_raw", texts)]:
        lengths = [len(tokenizer.encode(value, truncation=False, verbose=False)) for value in strings]
        truncation[name] = {"over_77": sum(n > 77 for n in lengths), "max_tokens": max(lengths)}
    parts = {name: [] for name in recipe["views"]}
    with torch.inference_mode():
        for start in range(0, len(ids), args.batch_size):
            stop = min(start + args.batch_size, len(ids))
            amp = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
            with amp:
                for name, strings in [("text", cleaned), ("text_raw", texts)]:
                    inputs = tokenizer(strings[start:stop], padding=True, truncation=True,
                                       max_length=77, return_tensors="pt").to(device)
                    features = model.get_text_features(**inputs).float()
                    features = torch.nn.functional.normalize(features, dim=-1)
                    parts[name].append(features.cpu().numpy())
                images = []
                for guid in ids[start:stop]:
                    with Image.open(root / "data" / f"{guid}.jpg") as source:
                        images.append(source.convert("RGB"))
                for name, view in [("image", images), ("image_flip", [ImageOps.mirror(image) for image in images])]:
                    pixels = processor(images=view, return_tensors="pt")["pixel_values"].to(device)
                    features = model.get_image_features(pixel_values=pixels).float()
                    features = torch.nn.functional.normalize(features, dim=-1)
                    parts[name].append(features.cpu().numpy())
            print(f"Encoded {stop}/{len(ids)} paired examples ({time.perf_counter()-started:.1f}s)", flush=True)
    arrays = {name: np.concatenate(value).astype(np.float32) for name, value in parts.items()}
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Encoder emitted nonfinite features")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp.npz")
    np.savez_compressed(temporary, ids=np.asarray(ids), **arrays)
    temporary.replace(output)
    metadata = {
        "recipe": recipe, "encoding_counts": dict(encodings), "truncation": truncation,
        "dimensions": {name: list(value.shape) for name, value in arrays.items()},
        "seconds": time.perf_counter() - started,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "numpy": np.__version__,
        "encoder_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "encoder_trainable_parameters": 0,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved features and provenance: {output}", flush=True)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("project5"))
    parser.add_argument("--output", type=Path, default=Path("features/clip_features.npz"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    return args


if __name__ == "__main__":
    extract(parse_args())
