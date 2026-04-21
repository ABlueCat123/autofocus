"""
Mamba 选择性状态空间模块
实现选择性SSM的核心计算，A/B/C矩阵由输入动态调制
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    """
    选择性状态空间模型 (Selective SSM)

    核心思想: 传统SSM使用固定的(A, B, C)矩阵，而选择性SSM让这些矩阵
    依赖于输入动态调制，从而实现内容感知的序列建模。

    离散化递推:
        h_t = Ā·h_{t-1} + B̄·x_t
        y_t = C·h_t

    其中:
        Ā = exp(Δ·A)          # 离散化状态转移矩阵
        B̄ = (Δ·A)^{-1}·(Ā - I)·Δ·B  ≈ Δ·B  (简化)
        Δ = softplus(linear(x_t))    # 输入依赖的步长
        B = linear(x_t)              # 输入依赖的输入矩阵
        C = linear(x_t)              # 输入依赖的输出矩阵
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.1):
        """
        参数:
            d_model: 输入/输出维度
            d_state: SSM状态维度 N
            d_conv: 局部卷积宽度
            expand: 内部扩展因子
            dropout: Dropout比率
        """
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand

        # 输入投影: d_model -> 2*d_inner (分成x和gate两路)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # 局部卷积（捕捉局部模式，因果卷积：仅左侧填充）
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=0,
            groups=self.d_inner, bias=True
        )
        self.conv_pad = d_conv - 1  # 因果填充量（仅左侧）

        # SSM参数投影
        # Δ (步长): d_inner -> d_inner
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        # B (输入矩阵): d_inner -> d_state
        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        # C (输出矩阵): d_inner -> d_state
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)

        # A矩阵初始化: 使用HiPPO初始化
        # A = -exp(log_A)，确保负定（稳定性）
        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        A = A.unsqueeze(0).expand(self.d_inner, -1)  # (d_inner, d_state)
        self.log_A = nn.Parameter(torch.log(A))

        # D (跳跃连接): 直连项
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Dropout（在残差连接之前应用，避免对skip路径做正则化）
        self.dropout = nn.Dropout(dropout)

        # 层归一化
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            x: (B, L, d_model) 输入序列
        返回:
            y: (B, L, d_model) 输出序列
        """
        B, L, D = x.shape
        residual = x
        x = self.norm(x)

        # 输入投影 + 分裂
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x_inner, z = xz.chunk(2, dim=-1)  # 各 (B, L, d_inner)

        # 因果卷积：仅在左侧（时间前方）填充零
        x_conv = x_inner.transpose(1, 2)  # (B, d_inner, L)
        x_conv = F.pad(x_conv, (self.conv_pad, 0))  # 左侧填充
        x_conv = self.conv1d(x_conv)  # (B, d_inner, L)
        x_conv = x_conv.transpose(1, 2)  # (B, L, d_inner)
        x_conv = F.silu(x_conv)

        # SSM参数（输入依赖）
        dt = F.softplus(self.dt_proj(x_conv))     # (B, L, d_inner) 步长
        B_mat = self.B_proj(x_conv)                # (B, L, d_state)
        C_mat = self.C_proj(x_conv)                # (B, L, d_state)
        A = -torch.exp(self.log_A)                 # (d_inner, d_state) 负定

        # SSM递推（逐步计算，确保因果性）
        y = self._ssm_scan(x_conv, dt, A, B_mat, C_mat)  # (B, L, d_inner)

        # 跳跃连接 + 门控
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x_conv
        y = y * F.silu(z)  # 门控

        # 输出投影 + dropout + 残差
        y = self.dropout(self.out_proj(y)) + residual
        return y

    def _ssm_scan(self, x, dt, A, B, C):
        """
        SSM递推扫描

        参数:
            x: (B, L, d_inner) 卷积后的输入
            dt: (B, L, d_inner) 输入依赖的步长
            A: (d_inner, d_state) 状态转移矩阵（负值）
            B: (B, L, d_state) 输入矩阵
            C: (B, L, d_state) 输出矩阵
        返回:
            y: (B, L, d_inner) SSM输出
        """
        batch_size, seq_len, d_inner = x.shape
        d_state = A.shape[1]

        # 初始化隐状态
        h = torch.zeros(batch_size, d_inner, d_state, device=x.device)
        outputs = []

        for t in range(seq_len):
            # 离散化: Ā = exp(Δ_t · A)
            dt_t = dt[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
            A_bar = torch.exp(dt_t * A.unsqueeze(0))  # (B, d_inner, d_state)

            # 离散化输入矩阵: B̄ ≈ Δ_t · B_t
            B_t = B[:, t, :].unsqueeze(1)  # (B, 1, d_state)
            B_bar = dt_t * B_t  # (B, d_inner, d_state)

            # 状态更新: h_t = Ā·h_{t-1} + B̄·x_t
            x_t = x[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
            h = A_bar * h + B_bar * x_t  # (B, d_inner, d_state)

            # 输出: y_t = C_t · h_t
            C_t = C[:, t, :].unsqueeze(1)  # (B, 1, d_state)
            y_t = (h * C_t).sum(dim=-1)  # (B, d_inner)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # (B, L, d_inner)
        return y


class MambaBlock(nn.Module):
    """
    单个Mamba块 = SelectiveSSM（内含Pre-Norm + 残差连接 + Dropout）
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.1):
        super().__init__()
        self.ssm = SelectiveSSM(d_model, d_state, d_conv, expand, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssm(x)


class MambaEncoder(nn.Module):
    """
    多层Mamba编码器

    用于处理对焦历史序列：
        输入: (B, L, d_model) 特征序列
        输出: (B, L, d_model) 编码后序列
    """

    def __init__(self, d_model: int = 128, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: (B, L, d_model) 输入序列
        返回:
            y: (B, L, d_model) 编码后序列
        """
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)

    def init_streaming_state(self, batch_size: int = 1,
                              device: torch.device = None) -> list:
        """
        初始化流式推理的隐状态

        返回:
            states: list of per-layer hidden states,
                    每个元素为 (h, conv_cache)
                    h: (B, d_inner, d_state) SSM隐状态
                    conv_cache: (B, d_inner, d_conv-1) 卷积缓存
        """
        states = []
        for layer in self.layers:
            ssm = layer.ssm
            d_inner = ssm.d_inner
            d_state = ssm.d_state
            d_conv = ssm.d_conv
            dev = device or next(ssm.parameters()).device

            h = torch.zeros(batch_size, d_inner, d_state, device=dev)
            conv_cache = torch.zeros(batch_size, d_inner, d_conv - 1, device=dev)
            states.append((h, conv_cache))
        return states

    @torch.no_grad()
    def streaming_forward(self, x: torch.Tensor, states: list) -> tuple:
        """
        流式推理：处理单步输入，维护隐状态

        用于在线部署时逐步处理，无需重放完整序列。

        参数:
            x: (B, 1, d_model) 单步输入
            states: init_streaming_state() 返回的隐状态列表
        返回:
            y: (B, 1, d_model) 编码输出
            new_states: 更新后的隐状态列表
        """
        new_states = []
        for i, layer in enumerate(self.layers):
            ssm = layer.ssm
            h, conv_cache = states[i]
            residual = x
            x_norm = ssm.norm(x)

            xz = ssm.in_proj(x_norm)
            x_inner, z = xz.chunk(2, dim=-1)

            # 因果卷积：用缓存拼接
            x_conv = x_inner.transpose(1, 2)  # (B, d_inner, 1)
            x_conv = torch.cat([conv_cache, x_conv], dim=2)  # (B, d_inner, d_conv)
            new_conv_cache = x_conv[:, :, 1:]  # 更新缓存
            x_conv = ssm.conv1d(x_conv)
            x_conv = x_conv.transpose(1, 2)
            x_conv = F.silu(x_conv)

            dt = F.softplus(ssm.dt_proj(x_conv))
            B_mat = ssm.B_proj(x_conv)
            C_mat = ssm.C_proj(x_conv)
            A = -torch.exp(ssm.log_A)

            # 单步SSM更新
            dt_t = dt[:, 0, :].unsqueeze(-1)
            A_bar = torch.exp(dt_t * A.unsqueeze(0))
            B_t = B_mat[:, 0, :].unsqueeze(1)
            B_bar = dt_t * B_t
            x_t = x_conv[:, 0, :].unsqueeze(-1)
            h = A_bar * h + B_bar * x_t

            C_t = C_mat[:, 0, :].unsqueeze(1)
            y_t = (h * C_t).sum(dim=-1, keepdim=True).transpose(1, 2)

            y_t = y_t + ssm.D.unsqueeze(0).unsqueeze(0) * x_conv
            y_t = y_t * F.silu(z)
            y_t = ssm.out_proj(y_t) + residual

            new_states.append((h, new_conv_cache))
            x = y_t

        x = self.final_norm(x)
        return x, new_states
