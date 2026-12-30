"""无需下载的行为检查，以及完整实验保存结果的独立交叉核验。

仅运行离线检查：python code/verify.py
同时核验实验结果：python code/verify.py --results-dir results --data-dir project5
本程序不会重新训练、加载 CLIP、下载数据或改写实验结果。
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from data import LABELS, clean_text, read_rows
from experiment import get_groups, grouped_split, metrics
from models import FusionClassifier, count_parameters


def require(condition: bool, message: str) -> None:
    """核验失败时保留明确报错，避免在 python -O 下失效。"""
    if not condition:
        raise AssertionError(message)


def reference_metrics(gold: list[str], predicted: list[str]) -> dict:
    """用纯 Python 独立累计计数，不调用训练入口的指标实现。"""
    require(len(gold) == len(predicted) and len(gold) > 0, "预测与真值长度不符或为空")
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for truth, guess in zip(gold, predicted):
        require(truth in LABELS and guess in LABELS, "存在非法情感类别")
        matrix[LABELS.index(truth)][LABELS.index(guess)] += 1
    classes = {}
    for i, label in enumerate(LABELS):
        support = sum(matrix[i])
        guessed = sum(row[i] for row in matrix)
        true_positive = matrix[i][i]
        precision = true_positive / guessed if guessed else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * true_positive / (support + guessed) if support + guessed else 0.0
        classes[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return {
        "accuracy": sum(matrix[i][i] for i in range(len(LABELS))) / len(gold),
        "macro_f1": sum(item["f1"] for item in classes.values()) / len(LABELS),
        "per_class": classes,
        "confusion_matrix": matrix,
    }


def check_metrics(saved: dict, calculated: dict, context: str) -> None:
    """逐项核对总体、每类指标和混淆矩阵。"""
    require(saved["confusion_matrix"] == calculated["confusion_matrix"], f"{context}: 混淆矩阵不一致")
    for key in ("accuracy", "macro_f1"):
        require(math.isclose(saved[key], calculated[key], abs_tol=1e-10, rel_tol=0), f"{context}: {key} 不一致")
    for label in LABELS:
        for key, value in calculated["per_class"][label].items():
            require(math.isclose(saved["per_class"][label][key], value, abs_tol=1e-10, rel_tol=0),
                    f"{context}: {label}/{key} 不一致")


class OfflineChecks(unittest.TestCase):
    """覆盖模型梯度、指标方向、重复组划分和输入处理的独立样例。"""

    def test_six_models_and_modality_independence(self):
        torch.manual_seed(42)
        expected_parameters = {"text": 1539, "image": 1539, "early": 3075,
                               "mlp": 131587, "late": 3078, "gated": 68808}
        targets = torch.tensor([0, 1, 2, 0, 1, 2])
        for mode in expected_parameters:
            with self.subTest(mode=mode):
                model = FusionClassifier(mode)
                text = F.normalize(torch.randn(6, 512), dim=1).requires_grad_()
                image = F.normalize(torch.randn(6, 512), dim=1).requires_grad_()
                logits = model(text, image)
                self.assertEqual(tuple(logits.shape), (6, 3))
                self.assertTrue(torch.isfinite(logits).all())
                F.cross_entropy(logits, targets).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                self.assertEqual(count_parameters(model), expected_parameters[mode])
                model.eval()
                if mode == "text":
                    self.assertIsNone(image.grad)
                    self.assertIsNotNone(text.grad)
                    self.assertTrue(torch.equal(model(text, image), model(text, torch.randn_like(image))))
                elif mode == "image":
                    self.assertIsNone(text.grad)
                    self.assertIsNotNone(image.grad)
                    self.assertTrue(torch.equal(model(text, image), model(torch.randn_like(text), image)))
                else:
                    self.assertIsNotNone(text.grad)
                    self.assertIsNotNone(image.grad)

    def test_metrics_against_hand_calculation(self):
        gold = [0, 0, 0, 1, 1, 2, 2, 2]
        predictions = [0, 1, 1, 1, 2, 0, 2, 2]
        actual = metrics(gold, predictions)
        self.assertEqual(actual["confusion_matrix"], [[1, 2, 0], [0, 1, 1], [1, 0, 2]])
        self.assertAlmostEqual(actual["accuracy"], 0.5)
        self.assertAlmostEqual(actual["macro_f1"], 22 / 45)
        self.assertAlmostEqual(actual["per_class"][LABELS[0]]["precision"], 0.5)
        self.assertAlmostEqual(actual["per_class"][LABELS[0]]["recall"], 1 / 3)
        check_metrics(actual, reference_metrics([LABELS[x] for x in gold],
                                                [LABELS[x] for x in predictions]), "手工样例")
        # 没有预测出的类别应得到零 precision/F1，不能产生 NaN。
        missing = metrics([0, 1, 2], [0, 0, 0])
        self.assertEqual(missing["per_class"][LABELS[1]]["precision"], 0)
        self.assertAlmostEqual(missing["macro_f1"], 1 / 6)

    def test_grouped_split_complete_disjoint_and_stable(self):
        labels = np.arange(120, dtype=np.int64) % 3
        groups = [f"duplicate_{i // 2}" for i in range(len(labels))]
        full = np.arange(len(labels))
        train, valid = grouped_split(full, labels, groups, 0.2, 42)
        repeat = grouped_split(full, labels, groups, 0.2, 42)
        self.assertTrue(np.array_equal(train, repeat[0]))
        self.assertTrue(np.array_equal(valid, repeat[1]))
        self.assertEqual(set(train) | set(valid), set(full))
        self.assertFalse(set(train) & set(valid))
        self.assertFalse({groups[i] for i in train} & {groups[i] for i in valid})
        inner_train, inner_valid = grouped_split(train, labels, groups, 0.2, 43)
        self.assertEqual(set(inner_train) | set(inner_valid), set(train))
        for left, right in ((inner_train, inner_valid), (inner_train, valid), (inner_valid, valid)):
            self.assertFalse({groups[i] for i in left} & {groups[i] for i in right})

    def test_duplicate_groups_use_rgb_and_transitive_text_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            texts = ["different alpha", "Shared text!", "shared   text!",
                     "different delta", "@person #shared text! https://example.test"]
            for i, text in enumerate(texts, start=1):
                (root / "data" / f"{i}.txt").write_text(text, encoding="utf-8")
                # 1、2 像素相同但文件编码不同；2、3、5 文本相连，形成连通分量。
                color = (90, 10, 20) if i <= 2 else (i * 30, 80, 10)
                Image.new("RGB", (8, 8), color).save(root / "data" / f"{i}.jpg",
                                                    format="BMP" if i == 2 else "PNG")
            groups = get_groups([{"guid": str(i)} for i in range(1, 6)], root)
            self.assertEqual(len({groups[i] for i in (0, 1, 2, 4)}), 1)
            self.assertNotEqual(groups[0], groups[3])

    def test_csv_rejects_unsafe_guids_duplicates_and_malformed_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.txt"
            path.write_text("\ufeffguid,tag\n9,positive\n2,null\n", encoding="utf-8")
            self.assertEqual([r["guid"] for r in read_rows(path)], ["9", "2"])
            invalid = ["guid,tag\n../9,positive\n", "guid,tag\n1\\2,positive\n",
                       "guid,tag\n1,positive\n1,negative\n", "tag,guid\npositive,1\n",
                       "guid,tag\n1,positive,extra\n", "guid,tag\n1\n", "guid,tag\n"]
            for value in invalid:
                with self.subTest(value=value):
                    path.write_text(value, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_rows(path)

    def test_cleaning_preserves_hashtag_words_and_emoji(self):
        raw = "@name Wow &amp; joy! #Joy #好心情 😊 https://a.test/x www.b.test\nmail@example.com"
        self.assertEqual(clean_text(raw), "Wow & joy! Joy 好心情 😊 mail@example.com")
        self.assertEqual(clean_text("  #happy\t😊\n#开心  "), "happy 😊 开心")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_prediction_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["guid", "gold", "prediction", *["p_" + label for label in LABELS]]
        require(reader.fieldnames == expected, f"{path}: 预测 CSV 列不正确")
        rows = list(reader)
    require(len(rows) > 0, f"{path}: 预测为空")
    require(len({row["guid"] for row in rows}) == len(rows), f"{path}: 重复 guid")
    for row in rows:
        require(None not in row and all(value is not None for value in row.values()), f"{path}: 非法 CSV 行")
        require(row["prediction"] in LABELS, f"{path}: 非法预测类别")
        probabilities = [float(row["p_" + label]) for label in LABELS]
        require(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities), f"{path}: 非法概率")
        # 源 softmax 为 float32；允许计算与九位小数保存产生的舍入误差。
        require(abs(sum(probabilities) - 1) < 1e-6, f"{path}: 概率和不为 1")
        chosen = probabilities[LABELS.index(row["prediction"])]
        require(max(probabilities) - chosen < 1e-8, f"{path}: 预测类别与概率不一致")
    return rows


def verify_saved_results(root: Path, data_dir: Path) -> dict:
    """从逐样本输出重算指标，并核验划分、内层选优及原顺序测试输出。"""
    summary = load_json(root / "metrics.json")
    splits = load_json(root / "splits.json")
    selection = load_json(root / "selection.json")
    environment = load_json(root / "environment.json")
    seeds = environment["arguments"]["seeds"]
    training_rows = read_rows(data_dir / "train.txt")
    test_rows = read_rows(data_dir / "test_without_label.txt")
    by_id = {row["guid"]: row["tag"] for row in training_rows}
    full = set(by_id)
    require(summary["class_counts"] == dict(Counter(by_id.values())), "类别分布与原始有标签集不一致")
    split_sets = {key: set(values) for key, values in splits.items()}
    for key in ("train", "validation", "inner_train", "inner_validation"):
        require(len(splits[key]) == len(split_sets[key]), f"{key}: 划分内重复 guid")
    require(split_sets["train"] | split_sets["validation"] == full, "外层划分未完整覆盖有标签数据")
    require(not split_sets["train"] & split_sets["validation"], "外层训练/验证存在交集")
    require(split_sets["inner_train"] | split_sets["inner_validation"] == split_sets["train"],
            "内层划分未完整覆盖外层训练集")
    require(not split_sets["inner_train"] & split_sets["inner_validation"], "内层训练/验证存在交集")
    groups = get_groups(training_rows, data_dir)
    group_by_id = {row["guid"]: group for row, group in zip(training_rows, groups)}
    leaves = ("inner_train", "inner_validation", "validation")
    for i, left in enumerate(leaves):
        for right in leaves[i + 1:]:
            require(not {group_by_id[x] for x in split_sets[left]} &
                    {group_by_id[x] for x in split_sets[right]},
                    f"重复 RGB/原文/清洗文本跨越 {left} 与 {right}")

    require(selection["criterion"] == "inner_validation_macro_f1", "选优准则不是内层验证 Macro-F1")
    selected = selection["selected"]
    for mode, chosen in selected.items():
        candidates = [item for item in selection["search"] if item["mode"] == mode]
        require(candidates, f"{mode}: 缺少搜索记录")
        best = candidates[0]
        for candidate in candidates:
            if candidate["best_macro_f1"] > best["best_macro_f1"] + 1e-12:
                best = candidate
            require(candidate["train_size"] == len(splits["inner_train"]) and
                    candidate["valid_size"] == len(splits["inner_validation"]),
                    f"{mode}: 搜索样本数不匹配内层划分")
            run = root / "search" / f"{mode}_lr{candidate['config']['lr']}"
            history = load_json(run / "history.json")
            require(len(history) == candidate["epochs_run"], f"{run}: 日志轮次数不符")
            best_row = history[0]
            for row in history:
                if row["valid_macro_f1"] > best_row["valid_macro_f1"] + 1e-12:
                    best_row = row
            require(best_row["epoch"] == candidate["best_epoch"] and
                    math.isclose(best_row["valid_macro_f1"], candidate["best_macro_f1"], abs_tol=1e-12),
                    f"{run}: 最佳轮次/分数与内层历史不一致")
        require(chosen["config"] == best["config"] and chosen["best_epoch"] == best["best_epoch"] and
                math.isclose(chosen["best_macro_f1"], best["best_macro_f1"], abs_tol=1e-12),
                f"{mode}: 所选超参数不是内层最优")
    fusion_modes = ("early", "mlp", "late", "gated")
    expected_primary = max(fusion_modes, key=lambda mode: selected[mode]["best_macro_f1"])
    require(selection["primary_mode"] == expected_primary == summary["primary_mode"],
            "最终融合架构不是内层验证确定的方案")
    prediction_files = 0
    require(set(summary["validation"]) == set(FusionClassifier.MODES), "验证结果未覆盖六种模型")
    for mode, records in summary["validation"].items():
        require([record["seed"] for record in records] == seeds, f"{mode}: 验证种子不匹配本次运行配置")
        for record in records:
            seed = record["seed"]
            path = root / "validation_predictions" / f"{mode}_seed{seed}.csv"
            predictions = read_prediction_csv(path)
            require([row["guid"] for row in predictions] == splits["validation"], f"{path}: 验证 ID 顺序不符")
            require(all(row["gold"] == by_id[row["guid"]] for row in predictions), f"{path}: 真值与数据不符")
            calculated = reference_metrics([row["gold"] for row in predictions],
                                           [row["prediction"] for row in predictions])
            check_metrics(record, calculated, str(path))
            config = load_json(root / "validation_runs" / f"{mode}_seed{seed}" / "config.json")
            require(config["train_size"] == len(splits["train"]) and config["valid_size"] == 0 and
                    config["best_macro_f1"] is None and config["best_epoch"] == selected[mode]["best_epoch"],
                    f"{mode}/{seed}: 外层评估前的训练未使用固定内层轮次")
            prediction_files += 1
        for metric in ("accuracy", "macro_f1"):
            values = [record[metric] for record in records]
            for name, expected in (("mean", np.mean(values)), ("std", np.std(values, ddof=0))):
                require(math.isclose(summary["aggregate"][mode][metric][name], float(expected), abs_tol=1e-12),
                        f"{mode}: {metric}/{name} 聚合不一致")

    output = read_rows(root / "test_predictions.txt")
    require(len(test_rows) == len(output) == 511, "正式测试集应输出 511 条数据行（不含表头）")
    require([row["guid"] for row in output] == [row["guid"] for row in test_rows], "测试输出改变了原始 guid 顺序")
    require(all(row["tag"] in LABELS for row in output), "测试输出包含非法类别")
    require(not set(by_id) & {row["guid"] for row in test_rows}, "训练与测试 guid 重叠")
    probabilities = read_prediction_csv(root / "test_probabilities.csv")
    require([row["guid"] for row in probabilities] == [row["guid"] for row in test_rows], "测试概率 ID 顺序不符")
    require([row["prediction"] for row in probabilities] == [row["tag"] for row in output], "测试类别与概率 CSV 不符")
    manifest = load_json(root / "prediction_manifest.json")
    require(manifest["mode"] == expected_primary and manifest["rows"] == len(test_rows), "最终预测元数据不符")
    require(manifest["seeds"] == seeds and manifest["ensemble"] == "mean_probability", "最终预测种子/融合规则不符")
    require(manifest["labels"] == dict(Counter(row["tag"] for row in output)), "最终预测类别计数不符")
    test_hash = hashlib.sha256("\n".join(row["guid"] for row in test_rows).encode()).hexdigest()
    require(manifest["test_id_sha256"] == test_hash, "最终预测测试 ID 摘要不符")
    ensemble = load_json(root / "final" / "ensemble.json")
    require(ensemble["mode"] == expected_primary and ensemble["seeds"] == seeds and
            ensemble["feature_sha256"] == environment["feature_file_sha256"], "最终集成清单与本次实验不一致")
    require(ensemble["checkpoints"] == [f"seed{seed}/best.pt" for seed in seeds], "最终集成权重清单不符")
    for seed in manifest["seeds"]:
        config = load_json(root / "final" / f"seed{seed}" / "config.json")
        require(config["train_size"] == len(training_rows) and config["valid_size"] == 0 and
                config["best_macro_f1"] is None and config["best_epoch"] == selected[expected_primary]["best_epoch"],
                f"final/{seed}: 未按内层轮次使用完整有标签集重训")
    return {"validation_prediction_files": prediction_files, "labeled_rows": len(training_rows),
            "duplicate_groups": len(set(groups)), "test_rows": len(output), "primary_mode": expected_primary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, help="可选：核验已完成实验的结果目录")
    parser.add_argument("--data-dir", type=Path, default=Path("project5"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(OfflineChecks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    report = {"offline_checks": result.testsRun, "status": "passed"}
    if args.results_dir is not None:
        report["saved_results"] = verify_saved_results(args.results_dir, args.data_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
