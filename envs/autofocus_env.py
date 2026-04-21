"""
自动对焦 Gym 环境
基于Z-stack模拟的离散控制环境，支持PI-CL特征空间奖励
兼容 gymnasium / gym / 无依赖三种模式
"""
import numpy as np
import torch
from typing import Optional

# 兼容 gymnasium / gym / 无依赖
try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:
    try:
        import gym
        from gym import spaces
        _HAS_GYM = True
    except ImportError:
        _HAS_GYM = False

# 无gym时提供最小化的spaces替代
if not _HAS_GYM:
    class _Discrete:
        def __init__(self, n): self.n = n
        def contains(self, x): return 0 <= x < self.n

    class _Box:
        def __init__(self, low, high, shape, dtype):
            self.low, self.high, self.shape, self.dtype = low, high, shape, dtype

    class spaces:
        Discrete = _Discrete
        Box = _Box

_BaseEnv = gym.Env if _HAS_GYM else object


class AutoFocusEnv(_BaseEnv):
    """
    显微镜自动对焦环境

    状态 (observation):
        当前位置图像的PI-CL特征向量 (feature_dim,)

    动作空间 (9个离散动作):
        {-50, -20, -10, -5, 0, +5, +10, +20, +50} μm
        动作0-8分别对应上述步长，动作4(0μm)表示"停止对焦"

    奖励函数:
        r = w_feature · r_feature + w_step · r_step + w_stop · r_stop + w_boundary · r_boundary

        r_feature: 基于PI-CL特征空间的距离改善
            = (d_prev - d_curr) / d_init  （归一化的特征距离减少量）
        r_step: 每步时间惩罚（常数负值）
        r_stop: 选择停止动作时的奖励
            = w_stop 如果 |z_current - z_focus| < threshold
            = -w_stop 如果停止但未对焦
        r_boundary: 越界惩罚（z超出范围时）

    Episode终止条件:
        1. 选择停止动作（action=4，Δz=0）
        2. 达到最大步数
        3. z位置越界
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        z_stack_images: np.ndarray,
        z_positions: np.ndarray,
        focus_index: int,
        encoder: torch.nn.Module = None,
        feature_dim: int = 512,
        actions_um: list = None,
        reward_weights: dict = None,
        focus_threshold: float = 2.0,
        max_steps: int = 30,
        device: str = 'cpu',
        init_range: tuple = None
    ):
        """
        参数:
            z_stack_images: (N_z, 1, H, W) 归一化图像数组
            z_positions: (N_z,) z位置数组 (μm)
            focus_index: 最佳焦面索引
            encoder: PI-CL编码器（用于提取特征）
            feature_dim: 特征维度
            actions_um: 动作步长列表 (μm)
            reward_weights: 奖励权重字典
            focus_threshold: 对焦成功阈值 (μm)
            max_steps: 每episode最大步数
            device: 计算设备
            init_range: 初始位置范围 (min_z, max_z)，None则使用全范围
        """
        if _HAS_GYM:
            super().__init__()

        self.z_stack = torch.from_numpy(z_stack_images).float()  # (N_z, 1, H, W)
        self.z_positions = z_positions
        self.focus_index = focus_index
        self.focus_z = z_positions[focus_index]
        self.z_min = float(z_positions.min())
        self.z_max = float(z_positions.max())
        self.z_step = abs(z_positions[1] - z_positions[0]) if len(z_positions) > 1 else 0.5

        self.encoder = encoder
        self.feature_dim = feature_dim
        self.device = torch.device(device)
        self.max_steps = max_steps
        self.focus_threshold = focus_threshold
        self.init_range = init_range

        # 动作空间
        if actions_um is None:
            actions_um = [-50, -20, -10, -5, 0, 5, 10, 20, 50]
        self.actions_um = np.array(actions_um, dtype=np.float32)
        self.stop_action = int(np.where(self.actions_um == 0)[0][0])  # 停止动作索引
        self.action_space = spaces.Discrete(len(self.actions_um))

        # 观测空间（PI-CL特征向量）
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(feature_dim,), dtype=np.float32
        )

        # 奖励权重
        if reward_weights is None:
            reward_weights = {
                'w_feature': 1.0,
                'w_step': -0.1,
                'w_stop': 10.0,
                'w_boundary': -5.0,
                'focus_threshold': 2.0
            }
        self.rw = reward_weights
        self.focus_threshold = reward_weights.get('focus_threshold', focus_threshold)

        # Episode状态
        self.current_z = None
        self.current_step = 0
        self.initial_error = None
        self.prev_feat_dist = None

        # Episode-specific target: 焦面特征 z*_e
        self._compute_focus_feature()

        self.rng = np.random.default_rng()

    def _compute_focus_feature(self):
        """计算当前Z-stack的焦面特征向量 z*_e"""
        if self.encoder is not None:
            with torch.no_grad():
                focus_img = self.z_stack[self.focus_index:self.focus_index + 1].to(self.device)
                self.focus_feature = self.encoder.extract_features(focus_img).cpu().numpy().squeeze()
        else:
            self.focus_feature = np.zeros(self.feature_dim, dtype=np.float32)

    def _get_image_at_z(self, z: float) -> torch.Tensor:
        """获取给定z位置的图像（通过最近邻插值）"""
        idx = np.argmin(np.abs(self.z_positions - z))
        return self.z_stack[idx:idx + 1]  # (1, 1, H, W)

    def _get_feature(self, z: float) -> np.ndarray:
        """获取给定z位置的PI-CL特征"""
        if self.encoder is not None:
            with torch.no_grad():
                img = self._get_image_at_z(z).to(self.device)
                feat = self.encoder.extract_features(img).cpu().numpy().squeeze()
            return feat
        else:
            # 无编码器时使用简单的z距离特征（测试用）
            feat = np.zeros(self.feature_dim, dtype=np.float32)
            feat[0] = z - self.focus_z
            return feat

    def _feature_distance(self, feat: np.ndarray) -> float:
        """计算当前特征到焦面特征的距离"""
        return float(np.linalg.norm(feat - self.focus_feature))

    def reset(self, seed=None, options=None):
        """
        重置环境，随机初始化z位置

        返回:
            observation: (feature_dim,) 初始特征
            info: 字典
        """
        if _HAS_GYM:
            super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 随机初始化z位置
        if self.init_range is not None:
            # init_range 是相对于焦面的偏移范围，clamp到Z-stack边界内
            z_low = max(self.z_min, self.focus_z + self.init_range[0])
            z_high = min(self.z_max, self.focus_z + self.init_range[1])
            if z_low >= z_high:
                z_low, z_high = self.z_min, self.z_max
        else:
            z_low, z_high = self.z_min, self.z_max

        self.current_z = self.rng.uniform(z_low, z_high)
        self.current_step = 0

        # 计算初始特征和距离
        feat = self._get_feature(self.current_z)
        self.prev_feat_dist = self._feature_distance(feat)
        self.initial_error = abs(self.current_z - self.focus_z)

        info = {
            'z_position': self.current_z,
            'focus_z': self.focus_z,
            'error': abs(self.current_z - self.focus_z),
            'step': 0
        }

        return feat, info

    def step(self, action: int):
        """
        执行一步对焦动作

        参数:
            action: 离散动作索引 (0~8)
        返回:
            observation, reward, terminated, truncated, info
        """
        assert self.action_space.contains(action)
        self.current_step += 1

        dz = self.actions_um[action]
        new_z = self.current_z + dz
        error = abs(new_z - self.focus_z)

        # ---------- 计算奖励 ----------
        reward = 0.0
        terminated = False
        truncated = False

        # 越界检查
        if new_z < self.z_min or new_z > self.z_max:
            reward += self.rw['w_boundary']
            new_z = np.clip(new_z, self.z_min, self.z_max)
            terminated = True
            # 越界时也计算特征（保持obs与reward一致）
            feat = self._get_feature(new_z)
            self.prev_feat_dist = self._feature_distance(feat)
        else:
            # r_feature: 特征距离改善
            feat = self._get_feature(new_z)
            curr_feat_dist = self._feature_distance(feat)
            if self.prev_feat_dist > 0:
                r_feature = (self.prev_feat_dist - curr_feat_dist) / (self.prev_feat_dist + 1e-8)
            else:
                r_feature = 0
            reward += self.rw['w_feature'] * r_feature

            # r_step: 对数递增时间惩罚（前几步轻，后续步骤递增）
            step_penalty = self.rw['w_step'] * np.log(self.current_step + 1) / np.log(self.max_steps + 1)
            reward += step_penalty

            # r_boundary: 双向边界奖励（接近焦面/远离焦面）
            epsilon_near = self.rw.get('epsilon_near', self.focus_threshold)
            epsilon_far = self.rw.get('epsilon_far', 40.0)
            delta_boundary = self.rw.get('delta_boundary', 1.0)
            if curr_feat_dist < epsilon_near:
                reward += delta_boundary   # 非常接近焦面
            elif curr_feat_dist > epsilon_far:
                reward -= delta_boundary   # 非常远离焦面

            # r_stop: 停止动作奖励/惩罚
            if action == self.stop_action:
                terminated = True
                if error < self.focus_threshold:
                    reward += self.rw['w_stop']  # 成功对焦
                else:
                    reward -= self.rw['w_stop'] * 0.5  # 错误停止

            self.prev_feat_dist = curr_feat_dist

        self.current_z = new_z

        # 超时截断
        if self.current_step >= self.max_steps:
            truncated = True

        # 获取观测
        obs = self._get_feature(self.current_z)

        info = {
            'z_position': self.current_z,
            'focus_z': self.focus_z,
            'error': abs(self.current_z - self.focus_z),
            'step': self.current_step,
            'action_um': float(dz)
        }

        return obs, reward, terminated, truncated, info

    def set_init_range(self, z_range: tuple):
        """设置初始z范围（用于课程学习）"""
        self.init_range = z_range

    def update_z_stack(self, z_stack_images, z_positions, focus_index):
        """更新Z-stack数据（用于切换样本）"""
        self.z_stack = torch.from_numpy(z_stack_images).float()
        self.z_positions = z_positions
        self.focus_index = focus_index
        self.focus_z = z_positions[focus_index]
        self.z_min = z_positions[0]
        self.z_max = z_positions[-1]
        self._compute_focus_feature()
