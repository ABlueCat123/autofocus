"""
OTF残差补偿网络 g_φ
用于L_OTF物理损失中补偿OTF解析公式与实际传递函数的差异
"""
import torch
import torch.nn as nn


class ResidualNet(nn.Module):
    """
    OTF残差补偿网络 g_φ

    输入: 两个离焦量 (Δz_i, Δz_j)
    输出: 残差补偿值 g_φ(Δz_i, Δz_j)

    设计思路:
        OTF解析公式 D_theory(Δz_i, Δz_j) 是近似值，与真实系统之间存在系统偏差。
        残差网络学习: g_φ(Δz_i, Δz_j) ≈ D_real - D_theory
        则修正后的物理距离: D̂_PSF = D_theory + g_φ

    结构: 2层MLP
        (Δz_i, Δz_j) → Linear(2, hidden) → ReLU → Linear(hidden, hidden) → ReLU → Linear(hidden, 1)
    """

    def __init__(self, hidden_dim: int = 64):
        """
        参数:
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

        # 初始化为接近零输出（残差初始应为小值）
        self._init_weights()

    def _init_weights(self):
        """将最后一层权重初始化为小值，使初始残差接近零"""
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 最后一层用更小的初始化
        last_linear = self.net[-1]
        nn.init.normal_(last_linear.weight, std=0.01)
        nn.init.zeros_(last_linear.bias)

    def forward(self, dz_i: torch.Tensor, dz_j: torch.Tensor = None) -> torch.Tensor:
        """
        参数:
            dz_i: (B,) 或 (B, 1) 第一个离焦量 (μm)
            dz_j: (B,) 或 (B, 1) 第二个离焦量 (μm)；None时退化为单输入（兼容旧调用）
        返回:
            residual: (B,) 残差补偿值
        """
        if dz_i.dim() == 1:
            dz_i = dz_i.unsqueeze(-1)  # (B, 1)
        if dz_j is None:
            # 兼容旧的单输入调用：第二个输入用零
            dz_j = torch.zeros_like(dz_i)
        if dz_j.dim() == 1:
            dz_j = dz_j.unsqueeze(-1)  # (B, 1)

        x = torch.cat([dz_i, dz_j], dim=-1)  # (B, 2)
        residual = self.net(x).squeeze(-1)  # (B,)
        return residual
