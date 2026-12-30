"""汇总真实验证结果、生成对比图和bad-case ID（不导出原始数据）。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    root = args.results_dir
    result = json.loads((root / "metrics.json").read_text("utf-8"))
    selection = json.loads((root / "selection.json").read_text("utf-8"))
    lines = ["# 实验五实际运行结果", "", "由 code/analyze.py 从原始 JSON/逐行预测生成。",
             "", f"主模型（仅内层验证选定）：{result['primary_mode']}。", "",
             "| 模型 | 参数量 | 选定轮次 | Accuracy（均值±标准差） | Macro-F1（均值±标准差） |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for mode, values in result["aggregate"].items():
        selected = selection["selected"][mode]
        a, f = values["accuracy"], values["macro_f1"]
        lines.append(f"| {mode} | {selected['parameters']} | {selected['best_epoch']} | "
                     f"{a['mean']:.4f} ± {a['std']:.4f} | {f['mean']:.4f} ± {f['std']:.4f} |")
    lines += ["", "标准差为固定划分上三个初始化种子的总体标准差，并非跨数据划分置信区间。",
              "", "## 输入处理探索", "", "固定主模型结构、超参、轮次与划分，只替换指定处理。"]
    for variant, values in result["exploration"].items():
        scores = [r["macro_f1"] for r in values]
        lines.append(f"- {variant}: Macro-F1={np.mean(scores):.4f} ± {np.std(scores):.4f}")
    lines += ["", "## 主模型推理时屏蔽模态", "", "该诊断不重训，和重新训练单模态模型的消融含义不同。"]
    for variant, values in result["masking_diagnostic"].items():
        scores = [r["macro_f1"] for r in values]
        lines.append(f"- {variant}: Macro-F1={np.mean(scores):.4f} ± {np.std(scores):.4f}")
    lines += ["", "测试集无标签，test_predictions.txt 仅为预测，未报告测试准确率。",
              "", "early 与 late 均为线性决策函数族；缩放、优化和正则化可能使结果不同，不能据此断言结构表达能力不同。"]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    primary = result["primary_mode"]
    seeds = [r["seed"] for r in result["validation"][primary]]
    path = root / "validation_predictions" / f"{primary}_seed{seeds[0]}.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        bad = [r for r in csv.DictReader(handle) if r["gold"] != r["prediction"]]
    bad.sort(key=lambda r: max(float(r[k]) for k in r if k.startswith("p_")), reverse=True)
    with (root / "bad_cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["guid", "gold", "prediction", "p_negative", "p_neutral", "p_positive"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(bad)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(result["aggregate"])
    means = [result["aggregate"][m]["macro_f1"]["mean"] for m in names]
    stds = [result["aggregate"][m]["macro_f1"]["std"] for m in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, means, yerr=stds, capsize=4, color=["#555555" if m != primary else "#347aa8" for m in names])
    ax.set(ylabel="Validation Macro-F1", ylim=(0, 1), title="Frozen CLIP features: three initialization seeds")
    for i, score in enumerate(means):
        ax.text(i, score + stds[i] + 0.015, f"{score:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(root / "validation_comparison.png", dpi=180)
    plt.close(fig)
    print("已生成summary.md、bad_cases.csv与validation_comparison.png。")


if __name__ == "__main__":
    main()
