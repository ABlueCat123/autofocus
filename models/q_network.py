"""
Mamba序列Q网络
结构: Linear投影 → Mamba×2 → Q-Head
输入对焦历史序列，输出各动作的Q值
"""
import torch
import torch.nn as nn
from models.mamba_ssm import MambaEncoder


class MambaQNetwork(nn.Module):
    """
    基于Mamba的序列Q网络

    处理流程:
        1. 将PI-CL特征(512d) + 动作嵌入 → 投影到d_model维度
        2. Mamba编码序列历史
        3. 取最后一步的输出，通过Q-Head预测各动作Q值

    输入: 对焦历史序列 [(obs_1, a_1), (obs_2, a_2), ..., (obs_t, a_t)]
    输出: Q(s_t, a) for all a
    """

    def __init__(self, obs_dim: int = 512, num_actions: int = 9,
                 d_model: int = 128, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, num_layers: int = 2, dropout: float = 0.1):
        """
        参数:
            obs_dim: 观测特征维度（PI-CL输出维度）
            num_actions: 动作数量
            d_model: Mamba模型维度
            d_state: SSM状态维度
            d_conv: 局部卷积宽度
            expand: 扩展因子
            num_layers: Mamba层数
            dropout: Dropout比率
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.d_model = d_model

        # 动作嵌入
        self.action_embed = nn.Embedding(num_actions, 32)

        # 输入投影: obs_dim + action_embed_dim → d_model
        self.input_proj = nn.Sequential(
            nn.Linear(obs_dim + 32, d_model),
            nn.ReLU(inplace=True),
            nn.LayerNorm(d_model)
        )

        # 仅观测投影（用于序列第一步，无前序动作）
        self.obs_only_proj = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.ReLU(inplace=True),
            nn.LayerNorm(d_model)
        )

        # Mamba序列编码器
        self.mamba = MambaEncoder(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            num_layers=num_layers,
            dropout=dropout
        )

        # Q-Head: Dueling DQN结构
        # 价值流 V(s)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 2, 1)
        )

        # 优势流 A(s, a)
        self.advantage_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 2, num_actions)
        )

    def forward(self, obs_seq: torch.Tensor,
                action_seq: torch.Tensor = None,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播

        参数:
            obs_seq: (B, L, obs_dim) 观测序列
            action_seq: (B, L) 动作序列（长整型索引）
                如果为None，使用仅观测投影
            mask: (B, L) 有效位置掩码（1=有效, 0=填充），None则全部有效
        返回:
            q_values: (B, num_actions) 最后一步的Q值
        """
        B, L, _ = obs_seq.shape

        if action_seq is not None:
            # 动作嵌入
            act_embed = self.action_embed(action_seq)  # (B, L, 32)
            # 拼接观测和动作
            combined = torch.cat([obs_seq, act_embed], dim=-1)  # (B, L, obs_dim+32)
            projected = self.input_proj(combined)  # (B, L, d_model)
        else:
            projected = self.obs_only_proj(obs_seq)  # (B, L, d_model)

        # 对填充位置置零，防止污染Mamba隐状态
        if mask is not None:
            projected = projected * mask.unsqueeze(-1)  # (B, L, d_model)

        # Mamba编码
        encoded = self.mamba(projected)  # (B, L, d_model)

        # 取最后一步
        last_hidden = encoded[:, -1, :]  # (B, d_model)

        # Dueling Q值计算: Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
        value = self.value_head(last_hidden)          # (B, 1)
        advantage = self.advantage_head(last_hidden)  # (B, num_actions)
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)

        return q_values

    def get_q_for_sequence(self, obs_seq: torch.Tensor,
                           action_seq: torch.Tensor = None,
                           mask: torch.Tensor = None,
                           return_all_steps: bool = False) -> torch.Tensor:
        """
        获取序列中每一步或最后一步的Q值

        参数:
            obs_seq: (B, L, obs_dim)
            action_seq: (B, L)
            mask: (B, L) 有效位置掩码（1=有效, 0=填充），None则全部有效
            return_all_steps: 是否返回所有步的Q值
        返回:
            如果return_all_steps: (B, L, num_actions)
            否则: (B, num_actions) 最后一步的Q值
        """
        B, L, _ = obs_seq.shape

        if action_seq is not None:
            act_embed = self.action_embed(action_seq)
            combined = torch.cat([obs_seq, act_embed], dim=-1)
            projected = self.input_proj(combined)
        else:
            projected = self.obs_only_proj(obs_seq)

        if mask is not None:
            projected = projected * mask.unsqueeze(-1)

        encoded = self.mamba(projected)  # (B, L, d_model)

        if return_all_steps:
            # 对每一步都计算Q值
            value = self.value_head(encoded)          # (B, L, 1)
            advantage = self.advantage_head(encoded)  # (B, L, num_actions)
            q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
            return q_values
        else:
            last_hidden = encoded[:, -1, :]
            value = self.value_head(last_hidden)
            advantage = self.advantage_head(last_hidden)
            q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
            return q_values
