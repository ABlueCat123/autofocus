"""
OTF残差补偿网络 g_φ
用于L_OTF物理损失中补偿OTF解析公式与实际传递函数的差异
"""
import torch
import torch.nn as nn


class ResidualNet(nn.Module):
    """
    OTF残差补偿网络 g_φ

    输入: 离焦量 Δz（标量或batch）
    输出: 残差补偿值 g_φ(Δz)

    设计思路:
        OTF解析公式 E_theory(Δz) 是近似值，与真实OTF之间存在系统偏差。
        残差网络学习: g_φ(Δz) ≈ E_real(Δz) - E_theory(Δz)
        则修正后的OTF能量: E_corrected(Δz) = E_theory(Δz) + g_φ(Δz)

    结构: 2层MLP + 残差连接
        Δz → Linear(1, hidden) → ReLU → Linear(hidden, hidden) → ReLU → Linear(hidden, 1)
    """

    def __init__(self, hidden_dim: int = 64):
        """
        参数:
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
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

    def forward(self, dz: torch.Tensor) -> torch.Tensor:
        """
        参数:
            dz: (B,) 或 (B, 1) 离焦量张量 (μm)
        返回:
            residual: (B,) 残差补偿值
        """
        if dz.dim() == 1:
            dz = dz.unsqueeze(-1)  # (B, 1)
        residual = self.net(dz).squeeze(-1)  # (B,)
        return residual
