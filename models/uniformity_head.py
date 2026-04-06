"""
均匀性预测头：预测图像清晰度的空间均匀性
用于区分 Z_flat（均匀清晰，uniformity≈1）和 Z_top（部分清晰，uniformity≈0）
"""
import torch
import torch.nn as nn


class UniformityHead(nn.Module):
    """
    均匀性预测MLP头

    接收PI-CL编码器的骨干特征(512d)，输出标量uniformity∈[0,1]
    - 1.0 = 图像各区域清晰度均匀（全清晰或全模糊）
    - 0.0 = 图像清晰度空间差异大（部分清晰部分模糊）

    训练标签: uniformity = 1 - normalize(SSV(z))
    """

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 128):
        """
        参数:
            feature_dim: 输入特征维度（PI-CL骨干输出）
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        参数:
            features: (B, feature_dim) PI-CL骨干特征
        返回:
            uniformity: (B, 1) 均匀性分数，值域[0,1]
        """
        return self.mlp(features)
