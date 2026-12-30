"""基于固定 CLIP 特征的单模态分类与多模态融合模型。"""

import math

import torch
from torch import nn


class FusionClassifier(nn.Module):
    """比较文本、图像以及四种融合方式，输出三个情感类别的 logits。

    ``text`` 和 ``image`` 应为形状 ``(样本数, dim)`` 的 CLIP 特征，
    并已逐样本进行 L2 归一化。模型统一将输入乘以 ``sqrt(dim)``，
    以避免特征维数增大时每维数值过小。特征提取器不属于本模型。

    ``mode`` 可取 ``text``、``image``、``early``、``mlp``、``late``、
    ``gated``。前两者只使用相应模态；early 对拼接特征直接线性分类；
    mlp 对拼接特征使用一层隐藏层；late 平均两个独立分类头的 logits；
    gated 按每个样本学到的两个模态权重融合独立分类头的 logits。
    """

    MODES = ("text", "image", "early", "mlp", "late", "gated")

    def __init__(
        self,
        mode: str,
        dim: int = 512,
        hidden: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"未知融合方式 {mode!r}，应为 {self.MODES} 之一")
        if dim <= 0 or hidden <= 0:
            raise ValueError("dim 和 hidden 必须为正整数")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout 必须位于 [0, 1]")
        self.mode = mode
        self.dim = dim
        self.input_scale = math.sqrt(dim)

        if mode in ("text", "late", "gated"):
            self.text_head = nn.Linear(dim, 3)
        if mode in ("image", "late", "gated"):
            self.image_head = nn.Linear(dim, 3)
        if mode == "early":
            self.classifier = nn.Linear(2 * dim, 3)
        elif mode == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(2 * dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 3),
            )
        elif mode == "gated":
            self.gate = nn.Sequential(
                nn.Linear(2 * dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 2),
                nn.Softmax(dim=-1),
            )

    def forward(self, text: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """返回形状为 ``(样本数, 3)`` 的未归一化类别分数。"""
        text = text * self.input_scale
        image = image * self.input_scale
        if self.mode == "text":
            return self.text_head(text)
        if self.mode == "image":
            return self.image_head(image)
        if self.mode in ("early", "mlp"):
            return self.classifier(torch.cat((text, image), dim=-1))

        text_logits = self.text_head(text)
        image_logits = self.image_head(image)
        if self.mode == "late":
            return (text_logits + image_logits) / 2
        weights = self.gate(torch.cat((text, image), dim=-1))
        return weights[:, :1] * text_logits + weights[:, 1:] * image_logits


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """统计模型参数量；默认仅统计参与梯度更新的参数。"""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad or not trainable_only
    )
