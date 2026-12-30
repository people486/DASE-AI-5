"""训练、选择融合结构、消融、全量重训及测试预测的一键入口。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from PIL import Image

from data import LABELS, clean_text, read_rows, read_text
from features import source_manifest
from models import FusionClassifier, count_parameters


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def metrics(y, prediction):
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, dtype=int), np.asarray(prediction, dtype=int)), 1)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=precision + recall > 0)
    return {"accuracy": float(tp.sum() / max(cm.sum(), 1)), "macro_f1": float(f1.mean()),
            "per_class": {label: {"precision": float(precision[k]), "recall": float(recall[k]),
                                  "f1": float(f1[k]), "support": int(cm[k].sum())}
                          for k, label in enumerate(LABELS)}, "confusion_matrix": cm.tolist()}


def grouped_split(indices, labels, groups, fraction, seed):
    """按重复内容分组，贪心接近各类别目标比例，避免重复内容跨集合。"""
    rng = np.random.default_rng(seed)
    grouped = {}
    for i in indices:
        grouped.setdefault(groups[int(i)], []).append(int(i))
    buckets = list(grouped.values())
    rng.shuffle(buckets)
    buckets.sort(key=len, reverse=True)
    total = np.bincount(labels[indices], minlength=3).astype(float)
    targets = np.stack([total * (1 - fraction), total * fraction])
    counts = np.zeros((2, 3))
    assigned = [[], []]
    for bucket in buckets:
        delta = np.bincount(labels[bucket], minlength=3)
        costs = []
        for side in [0, 1]:
            candidate = counts.copy()
            candidate[side] += delta
            costs.append(float(((candidate - targets) ** 2 / np.maximum(targets, 1)).sum()))
        side = int(np.argmin(costs))
        assigned[side].extend(bucket)
        counts[side] += delta
    a, b = (np.array(sorted(x), dtype=np.int64) for x in assigned)
    if not len(a) or not len(b) or any(np.bincount(labels[x], minlength=3).min() == 0 for x in [a, b]):
        raise ValueError("分组划分后存在空集合或缺失类别，请检查数据规模。")
    assert not ({groups[i] for i in a} & {groups[i] for i in b})
    return a, b


def get_groups(rows, data_dir):
    """完全相同RGB像素、规范化原文或清洗文本的连通分组，只用于划分。"""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        stem = data_dir / "data" / row["guid"]
        with Image.open(stem.with_suffix(".jpg")) as source:
            image = source.convert("RGB")
            image_key = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        raw = read_text(stem.with_suffix(".txt"))
        keys = [("image", image_key)]
        for kind, text in [("raw", raw), ("clean", clean_text(raw))]:
            normalized = " ".join(text.lower().split())
            if normalized:
                keys.append((kind, normalized))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return [str(find(i)) for i in range(len(rows))]


def predict(model, text, image, indices, device, mask=None):
    model.eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(indices), 512):
            ids = indices[start:start + 512]
            t, v = text[ids].to(device), image[ids].to(device)
            if mask == "text":
                t = torch.zeros_like(t)
            elif mask == "image":
                v = torch.zeros_like(v)
            logits.append(model(t, v).cpu())
    return torch.cat(logits).numpy()


def train(mode, text, image, labels, train_idx, valid_idx, config, seed, device,
          run_dir, max_epochs, patience, flip=None):
    """仅 valid_idx 用于选轮次；固定轮次重训时 valid_idx=None。"""
    seed_all(seed)
    model = FusionClassifier(mode, dim=text.shape[1], hidden=config["hidden"], dropout=config["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    x = text[train_idx].to(device)
    v = image[train_idx].to(device)
    vf = flip[train_idx].to(device) if flip is not None else None
    y = torch.as_tensor(labels[train_idx], dtype=torch.long, device=device)
    loss_fn = nn.CrossEntropyLoss()
    best_score, best_epoch, best_state = -1.0, 0, None
    logs = []
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        vv = v
        if vf is not None:
            use_flip = torch.rand((len(v), 1), device=device) < 0.5
            vv = torch.where(use_flip, vf, v)
        opt.zero_grad(set_to_none=True)
        output = model(x, vv)
        loss = loss_fn(output, y)
        if not torch.isfinite(loss):
            raise RuntimeError("训练loss出现非有限值。")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        row = {"epoch": epoch, "loss": float(loss.detach().cpu())}
        if valid_idx is not None:
            out = predict(model, text, image, valid_idx, device)
            val = metrics(labels[valid_idx], out.argmax(1))
            row.update({"valid_accuracy": val["accuracy"], "valid_macro_f1": val["macro_f1"]})
            # 同分保留较早轮次，避免用额外隐式准则挑选。
            if val["macro_f1"] > best_score + 1e-12:
                best_score, best_epoch = val["macro_f1"], epoch
                best_state = {k: z.detach().cpu().clone() for k, z in model.state_dict().items()}
        else:
            best_epoch = epoch
        logs.append(row)
        if valid_idx is not None and epoch - best_epoch >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seconds = time.perf_counter() - started
    info = {"mode": mode, "seed": seed, "config": config, "best_epoch": best_epoch,
            "best_macro_f1": best_score if valid_idx is not None else None,
            "train_size": len(train_idx), "valid_size": 0 if valid_idx is None else len(valid_idx),
            "parameters": count_parameters(model), "seconds": seconds, "epochs_run": len(logs),
            "augmentation": "random_horizontal_flip_0.5" if flip is not None else "none"}
    save_json(run_dir / "history.json", logs)
    save_json(run_dir / "config.json", info)
    torch.save({**info, "state_dict": {k: z.detach().cpu() for k, z in model.state_dict().items()}}, run_dir / "best.pt")
    return model, info


def write_predictions(path, guids, gold, logits):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["guid", "gold", "prediction", *["p_" + x for x in LABELS]])
        for guid, target, prob in zip(guids, gold, probs):
            writer.writerow([guid, target, LABELS[int(prob.argmax())], *[f"{p:.9f}" for p in prob]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("project5"))
    parser.add_argument("--features", type=Path, default=Path("features/clip_features.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-exploration", action="store_true", help="跳过清洗/翻转扩展实验")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("epochs、patience须为正数，seeds不能重复。")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    rows = read_rows(args.data_dir / "train.txt")
    test_rows = read_rows(args.data_dir / "test_without_label.txt")
    if any(r["tag"] not in LABELS for r in rows) or any(r["tag"] != "null" for r in test_rows):
        raise ValueError("训练标签或测试占位符不合法。")
    if {r["guid"] for r in rows} & {r["guid"] for r in test_rows}:
        raise ValueError("训练与测试guid重叠。")
    archive = np.load(args.features, allow_pickle=False)
    metadata_path = args.features.with_suffix(".json")
    if not metadata_path.exists():
        raise ValueError("缺少特征来源元数据，请先运行features.py。")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("recipe", {}).get("source") != source_manifest(args.data_dir, [r["guid"] for r in rows + test_rows]):
        raise ValueError("原始数据与特征缓存不一致，请重新提取特征。")
    feature_ids = archive["ids"].astype(str).tolist()
    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("特征缓存含重复guid。")
    index = {guid: i for i, guid in enumerate(feature_ids)}
    all_rows = rows + test_rows
    order = [index[r["guid"]] for r in all_rows]
    t = torch.from_numpy(archive["text"][order].astype(np.float32))
    v = torch.from_numpy(archive["image"][order].astype(np.float32))
    if t.shape != v.shape or t.ndim != 2 or not torch.isfinite(t).all() or not torch.isfinite(v).all():
        raise ValueError("特征维度不符或包含非有限值。")
    for name, matrix in [("text", t), ("image", v)]:
        if not torch.allclose(matrix.norm(dim=1), torch.ones(len(matrix)), atol=0.002, rtol=0):
            raise ValueError(f"{name}特征不是L2归一化向量。")
    labels = np.array([LABELS.index(r["tag"]) for r in rows], dtype=np.int64)
    groups = get_groups(rows, args.data_dir)
    full = np.arange(len(rows))
    development, validation = grouped_split(full, labels, groups, 0.2, 42)
    inner_train, inner_valid = grouped_split(development, labels, groups, 0.2, 43)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "splits.json", {name: [rows[i]["guid"] for i in ids] for name, ids in
                                   [("train", development), ("validation", validation),
                                    ("inner_train", inner_train), ("inner_validation", inner_valid)]})
    save_json(root / "environment.json", {"python": platform.python_version(), "torch": torch.__version__,
              "numpy": np.__version__, "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "labels": LABELS, "arguments": {k: str(z) if isinstance(z, Path) else z for k, z in vars(args).items()},
              "feature_file_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest()})
    modes = ["text", "image", "early", "mlp", "late", "gated"]
    selected, search = {}, []
    for mode in modes:
        for lr in [0.003, 0.01]:
            config = {"lr": lr, "weight_decay": 0.01, "hidden": 128, "dropout": 0.3}
            _, info = train(mode, t, v, labels, inner_train, inner_valid, config, 42, device,
                            root / "search" / f"{mode}_lr{lr}", args.epochs, args.patience)
            search.append(info)
            if mode not in selected or info["best_macro_f1"] > selected[mode]["best_macro_f1"] + 1e-12:
                selected[mode] = info
            print(f"search {mode} lr={lr} inner_F1={info['best_macro_f1']:.4f} epoch={info['best_epoch']}", flush=True)
    # 架构、学习率与轮次全部只通过内层验证确定，外层验证只作统一评估。
    primary = max(["early", "mlp", "late", "gated"], key=lambda m: selected[m]["best_macro_f1"])
    save_json(root / "selection.json", {"primary_mode": primary, "criterion": "inner_validation_macro_f1",
                                        "selected": selected, "search": search})
    evaluations, masked = {}, {}
    for mode in modes:
        evaluations[mode] = []
        for seed in args.seeds:
            model, info = train(mode, t, v, labels, development, None, selected[mode]["config"], seed, device,
                                root / "validation_runs" / f"{mode}_seed{seed}", selected[mode]["best_epoch"], args.patience)
            logits = predict(model, t, v, validation, device)
            result = metrics(labels[validation], logits.argmax(1))
            evaluations[mode].append({"seed": seed, **result, "train_seconds": info["seconds"]})
            write_predictions(root / "validation_predictions" / f"{mode}_seed{seed}.csv",
                              [rows[i]["guid"] for i in validation], [rows[i]["tag"] for i in validation], logits)
            if mode == primary:
                for missing in ["text", "image"]:
                    pred = predict(model, t, v, validation, device, mask=missing).argmax(1)
                    masked.setdefault("missing_" + missing, []).append({"seed": seed, **metrics(labels[validation], pred)})
            print(f"valid {mode} seed={seed} acc={result['accuracy']:.4f} F1={result['macro_f1']:.4f}", flush=True)
    exploration = {}
    if not args.skip_exploration:
        variants = []
        for name in ["text_raw", "image_flip"]:
            if name in archive:
                matrix = archive[name]
                if matrix.shape != (len(feature_ids), t.shape[1]) or not np.isfinite(matrix).all():
                    raise ValueError(f"扩展特征{name}维度不符或包含非有限值。")
                if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=0.002, rtol=0):
                    raise ValueError(f"扩展特征{name}未L2归一化。")
        if "text_raw" in archive:
            variants.append(("raw_text", torch.from_numpy(archive["text_raw"][order].astype(np.float32)), None))
        if "image_flip" in archive:
            variants.append(("horizontal_flip", t, torch.from_numpy(archive["image_flip"][order].astype(np.float32))))
        # 保持主模型的超参和轮次不变，仅更换该项输入处理，控制其他变量。
        for name, text, flip in variants:
            exploration[name] = []
            for seed in args.seeds:
                model, _ = train(primary, text, v, labels, development, None, selected[primary]["config"], seed,
                                 device, root / "exploration" / f"{name}_seed{seed}", selected[primary]["best_epoch"], args.patience, flip)
                logits = predict(model, text, v, validation, device)
                exploration[name].append({"seed": seed, **metrics(labels[validation], logits.argmax(1))})
    summary = {"primary_mode": primary, "class_counts": dict(Counter(r["tag"] for r in rows)),
               "sizes": {"labeled": len(rows), "test": len(test_rows), "development": len(development),
                         "validation": len(validation), "inner_train": len(inner_train), "inner_validation": len(inner_valid)},
               "validation": evaluations, "masking_diagnostic": masked, "exploration": exploration,
               "aggregate": {mode: {key: {"mean": float(np.mean([r[key] for r in items])),
                                          "std": float(np.std([r[key] for r in items], ddof=0))}
                                      for key in ["accuracy", "macro_f1"]} for mode, items in evaluations.items()},
               "notes": ["单模态消融分别重新训练对应分类器；masking_diagnostic只屏蔽主融合模型输入，不重训。",
                         "外层验证不参与架构、学习率、轮次选择；探索结果不用于更换最终方案。",
                         "测试集无真值，不能报告测试准确率；三种子概率平均作为最终预测。"]}
    save_json(root / "metrics.json", summary)
    test_idx = np.arange(len(rows), len(all_rows))
    probabilities = []
    for seed in args.seeds:
        model, _ = train(primary, t, v, labels, full, None, selected[primary]["config"], seed, device,
                         root / "final" / f"seed{seed}", selected[primary]["best_epoch"], args.patience)
        logits = predict(model, t, v, test_idx, device)
        probabilities.append(torch.softmax(torch.from_numpy(logits), dim=1).numpy())
    save_json(root / "final" / "ensemble.json", {"mode": primary, "seeds": args.seeds,
              "feature_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
              "checkpoints": [f"seed{seed}/best.pt" for seed in args.seeds]})
    mean_prob = np.mean(probabilities, axis=0)
    predictions = [LABELS[i] for i in mean_prob.argmax(1)]
    with (root / "test_predictions.txt").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["guid", "tag"])
        writer.writerows((row["guid"], label) for row, label in zip(test_rows, predictions))
    write_predictions(root / "test_probabilities.csv", [r["guid"] for r in test_rows],
                      ["null"] * len(test_rows), np.log(np.maximum(mean_prob, 1e-12)))
    save_json(root / "prediction_manifest.json", {"mode": primary, "seeds": args.seeds,
              "ensemble": "mean_probability", "rows": len(test_rows), "labels": dict(Counter(predictions)),
              "test_id_sha256": hashlib.sha256("\n".join(r["guid"] for r in test_rows).encode()).hexdigest()})
    print(json.dumps(summary["aggregate"], ensure_ascii=False, indent=2), flush=True)
    print(f"完成：{root / 'test_predictions.txt'}", flush=True)


if __name__ == "__main__":
    main()
