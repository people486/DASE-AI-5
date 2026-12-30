"""审计标签、编码、文件完整性及重复内容；仅输出统计、ID和摘要指纹。

示例：python code/audit_data.py --data-dir project5 --output results/data_audit.json
此程序不训练模型，不修改或复制原始数据，只需 Pillow 与 Python 标准库。
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
import statistics
from PIL import Image



def describe(values):
    values = sorted(values)
    if not values:
        return None
    return {
        "min": values[0], "max": values[-1], "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": values[round((len(values) - 1) * .95)],
    }


def audit(data_dir):
    """返回审计结果。去重文本仅小写和折叠空白，不执行模型特征清洗。"""
    data_dir = Path(data_dir)
    rows = {}
    for split, name in [("train", "train.txt"), ("test", "test_without_label.txt")]:
        with (data_dir / name).open(encoding="utf-8-sig", newline="") as f:
            rows[split] = list(csv.DictReader(f))
    by_id = {r["guid"]: {"split": split, "tag": r["tag"]}
             for split, rs in rows.items() for r in rs}
    result = {
        "rows": {split: len(rs) for split, rs in rows.items()},
        "labels": {split: dict(Counter(r["tag"] for r in rs)) for split, rs in rows.items()},
        "duplicate_ids": {split: [k for k, n in Counter(r["guid"] for r in rs).items() if n > 1]
                          for split, rs in rows.items()},
        "train_test_id_overlap": sorted(set(r["guid"] for r in rows["train"]) &
                                        set(r["guid"] for r in rows["test"])),
        "missing_files": [], "image_errors": [], "utf8_errors": [],
        "decode_fallbacks": [], "empty_texts": [], "short_text_candidates": [],
    }
    hashes = {kind: defaultdict(list) for kind in ("image_bytes", "image_pixels", "text_bytes", "text_normalized")}
    dimensions, lengths, words = [], [], []
    modes = Counter()
    texts = {}
    for guid, meta in by_id.items():
        image = data_dir / "data" / (guid + ".jpg")
        text = data_dir / "data" / (guid + ".txt")
        if not image.exists(): result["missing_files"].append(str(image.relative_to(data_dir)))
        else:
            hashes["image_bytes"][hashlib.sha256(image.read_bytes()).hexdigest()].append(guid)
            try:
                with Image.open(image) as im:
                    im.load()
                    dimensions.append(im.size)
                    modes[im.mode] += 1
                    rgb = im.convert("RGB")
                    h = hashlib.sha256(str(im.size).encode() + rgb.tobytes()).hexdigest()
                    hashes["image_pixels"][h].append(guid)
            except Exception as e:
                result["image_errors"].append({"guid": guid, "error": str(e)})
        if not text.exists(): result["missing_files"].append(str(text.relative_to(data_dir)))
        else:
            raw = text.read_bytes()
            hashes["text_bytes"][hashlib.sha256(raw).hexdigest()].append(guid)
            try:
                value = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                result["utf8_errors"].append({"guid": guid, "error": str(e)})
                try:
                    value = raw.decode("gb18030")
                    result["decode_fallbacks"].append({"guid": guid, "encoding": "gb18030"})
                except UnicodeDecodeError:
                    value = raw.decode("utf-8", errors="replace")
                    result["decode_fallbacks"].append({"guid": guid, "encoding": "utf-8-replace"})
            texts[guid] = value.strip()
            normalized = " ".join(value.strip().lower().split())
            hashes["text_normalized"][hashlib.sha256(normalized.encode("utf-8")).hexdigest()].append(guid)
            lengths.append(len(value.strip()))
            words.append(len(value.split()))
            if not value.strip(): result["empty_texts"].append(guid)
    result["image_width"] = describe([s[0] for s in dimensions])
    result["image_height"] = describe([s[1] for s in dimensions])
    result["image_modes"] = dict(modes)
    result["text_characters"] = describe(lengths)
    result["text_whitespace_tokens"] = describe(words)
    result["duplicates"] = {}
    for kind, index in hashes.items():
        groups = []
        for h, guids in index.items():
            if len(guids) < 2: continue
            group = {"sha256": h, "samples": [{"guid": g, **by_id[g]} for g in guids]}
            tags = {by_id[g]["tag"] for g in guids if by_id[g]["split"] == "train"}
            group["train_label_conflict"] = len(tags) > 1
            group["cross_split"] = len({by_id[g]["split"] for g in guids}) > 1
            groups.append(group)
        result["duplicates"][kind] = {
            "groups": len(groups), "samples_in_groups": sum(len(g["samples"]) for g in groups),
            "cross_split_groups": sum(g["cross_split"] for g in groups),
            "train_conflict_groups": sum(g["train_label_conflict"] for g in groups),
            "details": groups,
        }
    for tag in ("positive", "neutral", "negative"):
        candidates = [r for r in rows["train"] if r["tag"] == tag and r["guid"] in texts]
        for r in sorted(candidates, key=lambda r: len(texts[r["guid"]]))[:3]:
            value = texts[r["guid"]]
            result["short_text_candidates"].append({
                **r, "characters": len(value), "whitespace_tokens": len(value.split()),
                "reason": "Short text; inspect paired image and validation prediction locally.",
            })
    actual = {p.stem for p in (data_dir / "data").glob("*.jpg")}
    result["image_file_count"] = len(actual)
    result["text_file_count"] = sum(1 for _ in (data_dir / "data").glob("*.txt"))
    result["unreferenced_image_ids"] = sorted(actual - set(by_id))
    result["utf8_error_counts_by_split"] = dict(Counter(by_id[r["guid"]]["split"] for r in result["utf8_errors"]))
    parent = {g: g for g in by_id}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    for kind in ("image_pixels", "text_normalized"):
        for group in result["duplicates"][kind]["details"]:
            guids = [r["guid"] for r in group["samples"]]
            for g in guids[1:]: parent[find(g)] = find(guids[0])
    groups = defaultdict(list)
    for g in by_id: groups[find(g)].append(g)
    train_groups = [gs for gs in groups.values() if any(by_id[g]["split"] == "train" for g in gs)]
    result["duplicate_connected_components"] = {
        "all": len(groups), "with_train": len(train_groups),
        "largest": max((len(gs) for gs in groups.values()), default=0),
        "train_group_assignment": {g: find(g) for g in by_id if by_id[g]["split"] == "train"},
    }
    result["text_normalization"] = "UTF-8, then GB18030, then UTF-8 replacement; strip, lower, whitespace collapse"
    result["pixel_hash_input"] = "str(original_size).encode() + RGB_pixel_bytes"
    return result


def summary(result):
    """从完整审计中移除逐条明细，便于终端和报告引用。"""
    concise = {k: v for k, v in result.items() if k not in (
        "duplicates", "unreferenced_image_ids", "utf8_errors", "decode_fallbacks",
        "duplicate_connected_components",
    )}
    concise["duplicates"] = {
        k: {a: b for a, b in v.items() if a != "details"}
        for k, v in result["duplicates"].items()
    }
    concise["duplicate_connected_components"] = {
        k: v for k, v in result["duplicate_connected_components"].items()
        if k != "train_group_assignment"
    }
    concise["utf8_error_count"] = len(result["utf8_errors"])
    concise["decode_fallback_counts"] = dict(Counter(r["encoding"] for r in result["decode_fallbacks"]))
    concise["unreferenced_image_count"] = len(result["unreferenced_image_ids"])
    return concise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("project5"),
                        help="数据目录，包含 train.txt、test_without_label.txt 和 data/。默认 project5。")
    parser.add_argument("--output", type=Path, default=Path("results/data_audit.json"),
                        help="JSON 审计结果，默认 results/data_audit.json。")
    args = parser.parse_args()
    result = audit(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary(result), ensure_ascii=False, indent=2))
    print("Saved audit:", args.output.resolve())


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
