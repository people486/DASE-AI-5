# 实验五：多模态情感分析

朱昕宇，10245501426。代码实现文本与图像配对的 `negative / neutral / positive` 三分类。GitHub 由本人上传；实验报告作为课程提交材料单独提供。

完整代码、实际训练记录、消融结果与 511 条测试预测均已生成。上传内容包括代码、说明和实验结果，不包含原始数据、预训练权重、特征缓存或虚拟环境。

本目录是“代码及可核验结果”版本，不是严格的最少文件集合。仅从头复现时需要 `code/`、`README.md`、`requirements.txt`；建议同时保留 `.gitignore` 和 `.gitattributes`。`results/` 可全部重新生成，保留它便于老师核对报告数字和现有预测；`delivery_manifest.json` 仅用于检查交付文件完整性。通过网页上传时不需要手动上传隐藏的 `.git/`。正式课程提交还需单独提供填写真实仓库地址后的 PDF 报告和 `results/test_predictions.txt`。

## 环境

本次实际运行：Windows 11、Python 3.12.14、PyTorch 2.6.0+cu124、RTX 4060 Laptop GPU 8 GB。支持 CPU；首次提取特征需联网下载约 605 MB 的 CLIP 权重，另有分词器等小文件。

```powershell
# 在本README所在的项目根目录执行
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# NVIDIA GPU：先安装实测的CUDA版本；仅CPU时可省略此行
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

依赖固定版本见 `requirements.txt`。程序自动选择可用 CUDA，也可通过 `--device cpu` 强制 CPU。不同硬件、PyTorch 版本以及半精度编码可能产生少量数值差异。

## 数据准备

将老师提供的 `project5.zip` 解压到项目根目录，保持如下结构。数据不由程序从其他来源下载。

```text
project5/
├── train.txt                  # guid,tag，4000条已标注样本
├── test_without_label.txt     # guid,tag，511条null占位
└── data/
    ├── 1.jpg
    ├── 1.txt
    └── ...
```

只使用两个清单引用的样本，忽略目录中额外的 358 对数据。训练标签分布为 positive=2388、negative=1193、neutral=419。严格优先按 UTF-8 读取文本，失败后尝试 GB18030，并记录实际编码；本次 1061 条需使用 GB18030。

## 一键运行

```powershell
python code/run_all.py
```

该命令会执行离线功能检查、完整数据审计、固定 CLIP 特征提取、超参搜索、六模型验证、输入处理探索、全量训练、测试预测和结果核对。源代码不依赖当前工作站上旧实验的路径。

数据存放在其他位置时：

```powershell
python code/run_all.py --data-dir "D:\你的目录\project5"
# 本地GitHub上传目录直接复用其父目录的数据
python code/run_all.py --data-dir ../project5
# 降低特征提取显存占用
python code/run_all.py --batch-size 16
```

默认输出到 `results/`，特征输出到 `features/clip_features.npz`，模型下载到 `.cache/huggingface/`。缓存复用会重新核对原始数据字节摘要、模型 revision、预处理描述和 ID 顺序；数据改变后应删除旧特征，或使用 `features.py --overwrite` 重新生成。分类头每次重新训练并覆盖同名结果；如需比较不同运行，请指定新的 `--output-dir`。测试集预测保留原始 ID 顺序，仅填入三类合法标签。

## 模型与公平比较

使用冻结的 CLIP ViT-B/32 图像/文本编码器，各输出 512 维 L2 归一化特征。编码器不使用本实验标签拟合；训练时将每维特征统一乘 `sqrt(512)`，只更新分类头。

| mode | 实现 |
| --- | --- |
| text | 文本特征 + 线性分类器 |
| image | 图像特征 + 线性分类器 |
| early | 拼接图文特征 + 线性分类器 |
| mlp | 拼接特征 + Linear(1024,128) + GELU + Dropout(0.3) + Linear(128,3) |
| late | 两个分类头的 logits 等权平均 |
| gated | 样本级门控网络学习两模态权重，再融合各自 logits |

完全相同的 RGB 图像、规范化原文或清洗后文本通过并查集连通分组，保证训练和验证之间无此类重复内容。约 80% 作为开发集，20% 作为外层验证；再从开发集划出约 20% 的内层验证。分组约束使实际数量为开发 3199、外层验证 801、内层训练 2559、内层验证 640。实际划分 ID 保存在 `results/splits.json`。

所有模型仅用内层验证 Macro-F1 选择学习率（0.003/0.01）和最佳轮次（最多150轮，patience=30），并在四种融合结构中选择主模型。随后固定轮次，用开发集重训并在外层验证统一评估；种子为 42、43、44。优化器为 AdamW，weight_decay=0.01，标准交叉熵，不做类别重采样，采用全批次训练和梯度范数裁剪5.0。固定随机种子并启用确定性算子。

单模态消融分别重训 text/image 分类器；另保留主模型推理时将某模态置零的诊断，两者分别记录。文本清洗保留话题词、emoji和情绪标点，去除 URL、@用户名并折叠空白。图像使用官方 224 像素缩放、中心裁剪及归一化。扩展实验比较原文特征，以及训练时以 0.5 概率使用水平翻转图像特征；两项均固定主模型配置和轮次，不用扩展实验的外层结果反向更换最终方案。

early 与 late 都属于线性决策函数族，其数值差异涉及缩放、优化和正则化；本实验不将此类差异解释为表达能力差异。

## 已完成的实际结果

以下为同一外层验证集上三次初始化的均值；完整均值、总体标准差、每类 Precision/Recall/F1、混淆矩阵在 `results/metrics.json`。标准差衡量初始化波动，不代表跨数据划分置信区间。

| 模型 | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| 文本 | 0.7054 | 0.5630 |
| 图像 | 0.7154 | 0.5825 |
| 早期线性融合 | 0.7228 | 0.6094 |
| MLP融合（内层选定主模型） | 0.7524 | 0.6191 |
| 后期融合 | 0.7495 | 0.6175 |
| 门控融合 | 0.7228 | 0.5907 |

MLP 主模型选定 lr=0.003、8轮。最终用全部4000条已标注数据独立训练三个种子，并平均概率输出511条预测。本次验证说明融合在该划分上优于单模态；原文探索的 Macro-F1 为0.6299、翻转探索为0.6178，不能声称清洗或翻转必然提升。测试集没有真值，因此不提供测试准确率。

## 单独运行与核验

```powershell
# 无需数据或联网的模型/指标/划分/读取测试
python code/verify.py
# 数据审计
python code/audit_data.py --data-dir project5 --output results/data_audit.json
# 提取或校验四种固定特征
python code/features.py --data-dir project5 --output features/clip_features.npz
# 正式训练、消融和预测
python code/experiment.py --data-dir project5 --features features/clip_features.npz --output-dir results
# 汇总、对比图和高置信误判ID
python code/analyze.py --results-dir results
# 核对逐行验证预测、内层选优、嵌套划分、重复内容分组、测试格式
python code/verify.py --results-dir results --data-dir project5
# 使用本地全量训练检查点独立重算预测（检查点不随代码上传，复现后生成）
python code/predict.py --output results/test_predictions_recomputed.txt
```

独立 CPU 预测已与训练入口输出逐字节比对一致。`--epochs`、`--patience`、`--seeds`、`--skip-exploration` 是 `code/experiment.py` 的参数，不是 `code/run_all.py` 的参数，可在特征提取后用于控制分类头实验成本；修改默认配置后的运行不等同于上述正式结果。

## 文件结构

```text
code/
├── run_all.py        一键入口，子进程失败立即停止
├── data.py           清单校验、编码兼容及文本清洗
├── audit_data.py     数据完整性、编码、重复与冲突标签审计
├── features.py       冻结CLIP特征、四视图、缓存来源校验
├── models.py         六种分类头
├── experiment.py     分组划分、内层选优、消融、全量训练和预测
├── predict.py        从当前ensemble清单加载分类头独立预测
├── analyze.py        JSON汇总、图表和误判分析
└── verify.py         离线检查及实际结果复核
results/
├── metrics.json / summary.md       真实验证指标与汇总
├── selection.json / splits.json    内层选优及划分ID
├── environment.json               实测环境和特征摘要
├── search/                        候选配置与逐轮日志
├── validation_runs/               外层重训配置与日志
├── validation_predictions/        逐行验证概率
├── exploration/                   输入处理对照的配置与日志
├── final/                         全量重训记录和ensemble清单
├── test_predictions.txt            511条正式测试预测
├── test_probabilities.csv          测试概率
├── bad_cases.csv                   主模型首个种子的验证误判ID
└── validation_comparison.png       三种子验证对比图
requirements.txt
.gitignore
```

本地运行会生成 `best.pt` 检查点；GitHub上传目录只保留配置和日志。`.gitignore` 排除了原始数据、权重、特征、环境和缓存。请勿将 `project5.zip` 或 `project5/data/` 提交到仓库。实际结果已随代码提供，重新运行会生成可预测的检查点。

## 参考与实现来源

实验数据和任务来自老师提供的 `project5.zip`、`实验五要求.pptx`。分类头、分组划分、训练流程、核验与分析代码为本实验实现；调用 Transformers 提供的 CLIP 模型/分词器/图像预处理，未复制其他学生仓库。

- Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html), ICML 2021。
- 官方 [OpenAI/CLIP 仓库](https://github.com/openai/CLIP)。
- 官方模型 [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)，固定 revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`。

数据中存在跨训练/测试的重复内容以及冲突标签；程序不通过查表填充测试标签。分组划分降低验证中的重复泄漏，但无法据此证明已排除预训练语料重叠，也未对预训练模型做领域微调。
