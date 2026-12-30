"""使用全量训练的多个分类头和固定CLIP特征，独立重算测试预测。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import LABELS, read_rows
from features import source_manifest
from models import FusionClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("project5"))
    parser.add_argument("--features", type=Path, default=Path("features/clip_features.npz"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/final"))
    parser.add_argument("--output", type=Path, default=Path("results/test_predictions.txt"))
    args = parser.parse_args()
    rows = read_rows(args.data_dir / "test_without_label.txt")
    train = read_rows(args.data_dir / "train.txt")
    meta = json.loads(args.features.with_suffix(".json").read_text("utf-8"))
    if meta["recipe"]["source"] != source_manifest(args.data_dir, [r["guid"] for r in train + rows]):
        raise ValueError("原始数据和特征缓存不一致。")
    data = np.load(args.features, allow_pickle=False)
    ids = data["ids"].astype(str).tolist()
    lookup = {guid: i for i, guid in enumerate(ids)}
    order = [lookup[r["guid"]] for r in rows]
    t = torch.from_numpy(data["text"][order].astype(np.float32))
    v = torch.from_numpy(data["image"][order].astype(np.float32))
    manifest = json.loads((args.checkpoint_dir / "ensemble.json").read_text("utf-8"))
    if manifest["feature_sha256"] != hashlib.sha256(args.features.read_bytes()).hexdigest():
        raise ValueError("分类头训练使用的特征与当前缓存不一致。")
    paths = [args.checkpoint_dir / f"seed{int(seed)}/best.pt" for seed in manifest["seeds"]]
    if not paths:
        raise FileNotFoundError("未找到全量训练检查点，请先运行experiment.py。")
    probabilities = []
    with torch.inference_mode():
        for path in paths:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["mode"] != manifest["mode"]:
                raise ValueError("检查点结构与ensemble.json不一致。")
            model = FusionClassifier(checkpoint["mode"], dim=t.shape[1], hidden=checkpoint["config"]["hidden"],
                                     dropout=checkpoint["config"]["dropout"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            probabilities.append(model(t, v).softmax(-1).numpy())
    predictions = np.mean(probabilities, axis=0).argmax(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["guid", "tag"])
        writer.writerows((row["guid"], LABELS[int(prediction)]) for row, prediction in zip(rows, predictions))
    print(f"已从{len(paths)}个检查点重算{len(rows)}条预测：{args.output}")


if __name__ == "__main__":
    main()
