"""
双目标自动对焦环境：同时定位 Z_flat（完全清晰层）和 Z_top（组织最高点）
支持两阶段episode：Phase 1 找 Z_flat → Phase 2 找 Z_top
"""
import numpy as np
import torch
from typing import Optional

from utils.metrics import sharpness_spatial_variance


class DualAutoFocusEnv:
    """
    双目标自动对焦环境

    两阶段Episode:
        Phase 1: 找 Z_flat（完全清晰层）
            - 观测: [PI-CL特征(512), uniformity(1), phase_flag=0(1)] = 514维
            - 奖励: 与原AutoFocusEnv相同（特征距离改善）
            - 终止: agent选择STOP → 记录Z_flat_found，切换到Phase 2

        Phase 2: 找 Z_top（组织最高点）
            - 观测: [PI-CL特征(512), uniformity(1), phase_flag=1(1)] = 514维
            - 奖励: SSV变化 + 向上移动引导
            - 终止: agent选择STOP → 记录Z_top_found，episode结束

    动作空间: 与原环境相同，9个离散动作
    """

    def __init__(
        self,
        z_stack_images: np.ndarray,
        z_positions: np.ndarray,
        focus_index_flat: int,
        focus_index_top: int,
        ssv_curve: np.ndarray,
        encoder: torch.nn.Module = None,
        uniformity_head: torch.nn.Module = None,
        feature_dim: int = 512,
        actions_um: list = None,
        reward_weights_p1: dict = None,
        reward_weights_p2: dict = None,
        focus_threshold: float = 2.0,
        top_threshold: float = 3.0,
        max_steps: int = 30,
        device: str = 'cpu',
        init_range: tuple = None
    ):
        """
        参数:
            z_stack_images: (N_z, 1, H, W) 图像
            z_positions: (N_z,) z位置 (μm)
            focus_index_flat: Z_flat的索引
            focus_index_top: Z_top的索引
            ssv_curve: (N_z,) 预计算的SSV曲线
            encoder: PI-CL编码器
            uniformity_head: 均匀性预测头
            feature_dim: 特征维度
            actions_um: 动作步长列表
            reward_weights_p1: Phase 1奖励权重
            reward_weights_p2: Phase 2奖励权重
            focus_threshold: Z_flat成功阈值 (μm)
            top_threshold: Z_top成功阈值 (μm)
            max_steps: 每phase最大步数
            device: 计算设备
            init_range: Phase 1初始z范围
        """
        self.z_stack = torch.from_numpy(z_stack_images).float()
        self.z_positions = z_positions
        self.focus_index_flat = focus_index_flat
        self.focus_index_top = focus_index_top
        self.z_flat_true = z_positions[focus_index_flat]
        self.z_top_true = z_positions[focus_index_top]
        self.z_min = float(z_positions.min())
        self.z_max = float(z_positions.max())

        self.ssv_curve = ssv_curve
        self.ssv_max = ssv_curve.max() if ssv_curve.max() > 0 else 1.0

        self.encoder = encoder
        self.uniformity_head = uniformity_head
        self.feature_dim = feature_dim
        self.obs_dim = feature_dim + 2  # feature + uniformity + phase_flag
        self.device = torch.device(device)
        self.max_steps = max_steps
        self.focus_threshold = focus_threshold
        self.top_threshold = top_threshold
        self.init_range = init_range

        # 动作空间
        if actions_um is None:
            actions_um = [-50, -20, -10, -5, 0, 5, 10, 20, 50]
        self.actions_um = np.array(actions_um, dtype=np.float32)
        self.stop_action = int(np.where(self.actions_um == 0)[0][0])
        self.num_actions = len(self.actions_um)

        # Phase 1 奖励权重
        if reward_weights_p1 is None:
            reward_weights_p1 = {
                'w_feature': 1.0, 'w_step': -0.1,
                'w_stop': 10.0, 'w_boundary': -5.0
            }
        self.rw1 = reward_weights_p1

        # Phase 2 奖励权重
        if reward_weights_p2 is None:
            reward_weights_p2 = {
                'w_ssv': 2.0, 'w_direction': 0.3,
                'w_step': -0.1, 'w_stop_top': 8.0
            }
        self.rw2 = reward_weights_p2

        # 预计算焦面特征
        self._compute_focus_feature()

        # Episode状态
        self.phase = 1
        self.current_z = None
        self.current_step = 0
        self.total_steps = 0
        self.z_flat_found = None
        self.prev_feat_dist = None
        self.prev_ssv = None
        self.rng = np.random.default_rng()

    def _compute_focus_feature(self):
        """预计算Z_flat的焦面特征"""
        if self.encoder is not None:
            with torch.no_grad():
                img = self.z_stack[self.focus_index_flat:self.focus_index_flat + 1].to(self.device)
                self.focus_feature = self.encoder.extract_features(img).cpu().numpy().squeeze()
        else:
            self.focus_feature = np.zeros(self.feature_dim, dtype=np.float32)

    def _get_observation(self, z: float) -> np.ndarray:
        """
        构造观测向量: [PI-CL特征(512), uniformity(1), phase_flag(1)]
        """
        idx = np.argmin(np.abs(self.z_positions - z))
        img = self.z_stack[idx:idx + 1].to(self.device)

        if self.encoder is not None:
            with torch.no_grad():
                feat = self.encoder.extract_features(img).cpu().numpy().squeeze()
        else:
            feat = np.zeros(self.feature_dim, dtype=np.float32)
            feat[0] = z - self.z_flat_true

        # 均匀性
        if self.uniformity_head is not None and self.encoder is not None:
            with torch.no_grad():
                feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(self.device)
                uniformity = self.uniformity_head(feat_tensor).cpu().item()
        else:
            # 回退: 用SSV近似
            uniformity = 1.0 - self.ssv_curve[idx] / (self.ssv_max + 1e-8)

        phase_flag = 0.0 if self.phase == 1 else 1.0
        obs = np.concatenate([feat, [uniformity, phase_flag]]).astype(np.float32)
        return obs

    def _get_ssv_at_z(self, z: float) -> float:
        """获取z位置的SSV值（优先从预计算曲线，回退到在线计算）"""
        idx = np.argmin(np.abs(self.z_positions - z))
        if self.ssv_curve is not None and idx < len(self.ssv_curve):
            return float(self.ssv_curve[idx])
        # 在线计算回退：从当前图像直接计算SSV（用于部署场景）
        img = self.z_stack[idx:idx + 1].to(self.device)
        if self.encoder is not None:
            with torch.no_grad():
                feat = self.encoder.extract_features(img).cpu().numpy().squeeze()
            if self.uniformity_head is not None:
                feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(self.device)
                uniformity = self.uniformity_head(feat_tensor).cpu().item()
                return max(0.0, 1.0 - uniformity)
        return 0.0

    def _feature_distance(self, obs: np.ndarray) -> float:
        """计算PI-CL特征到Z_flat焦面特征的距离"""
        feat = obs[:self.feature_dim]
        return float(np.linalg.norm(feat - self.focus_feature))

    def reset(self, seed=None, options=None):
        """重置环境到Phase 1"""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.phase = 1
        self.current_step = 0
        self.total_steps = 0
        self.z_flat_found = None
        self.prev_ssv = None

        # 随机初始化z（init_range 相对于焦面，clamp到Z-stack边界内）
        if self.init_range is not None:
            z_low = max(self.z_min, self.z_flat_true + self.init_range[0])
            z_high = min(self.z_max, self.z_flat_true + self.init_range[1])
            if z_low >= z_high:
                z_low, z_high = self.z_min, self.z_max
        else:
            z_low, z_high = self.z_min, self.z_max
        self.current_z = self.rng.uniform(z_low, z_high)

        obs = self._get_observation(self.current_z)
        self.prev_feat_dist = self._feature_distance(obs)

        info = {
            'z_position': self.current_z,
            'phase': self.phase,
            'z_flat_true': self.z_flat_true,
            'z_top_true': self.z_top_true,
            'error_flat': abs(self.current_z - self.z_flat_true),
            'step': 0,
            'total_steps': 0
        }
        return obs, info

    def step(self, action: int):
        """执行一步"""
        self.current_step += 1
        self.total_steps += 1

        dz = self.actions_um[action]
        new_z = self.current_z + dz

        terminated = False
        truncated = False
        reward = 0.0

        # 越界检查
        if new_z < self.z_min or new_z > self.z_max:
            penalty = self.rw1['w_boundary'] if self.phase == 1 else -3.0
            reward += penalty
            new_z = np.clip(new_z, self.z_min, self.z_max)
            terminated = True
            self.current_z = new_z
            obs = self._get_observation(self.current_z)
            info = self._make_info()
            return obs, reward, terminated, truncated, info

        if self.phase == 1:
            phase_before = self.phase
            reward, terminated = self._step_phase1(action, new_z)
            phase_switched = (self.phase != phase_before)
        else:
            phase_switched = False
            reward, terminated = self._step_phase2(action, new_z)

        self.current_z = new_z

        # 如果刚刚切换了Phase，用新z位置初始化Phase 2的prev_ssv
        if phase_switched:
            self.prev_ssv = self._get_ssv_at_z(self.current_z)

        # 超时截断
        if self.current_step >= self.max_steps:
            if self.phase == 1:
                # Phase 1超时：自动记录当前位置为Z_flat，切换Phase 2
                self.z_flat_found = self.current_z
                self._switch_to_phase2()
                phase_switched = True
            else:
                truncated = True

        obs = self._get_observation(self.current_z)
        info = self._make_info(phase_switched=phase_switched)
        return obs, reward, terminated, truncated, info

    def _step_phase1(self, action, new_z):
        """Phase 1: 找Z_flat（与原环境逻辑相同）
        Note: Phase 1的STOP不终止episode，而是切换到Phase 2（双阶段设计）
        """
        obs = self._get_observation(new_z)
        curr_feat_dist = self._feature_distance(obs)

        # r_feature
        if self.prev_feat_dist > 0:
            r_feature = (self.prev_feat_dist - curr_feat_dist) / (self.prev_feat_dist + 1e-8)
        else:
            r_feature = 0

        # r_step: 对数递增惩罚（与AutoFocusEnv一致）
        step_penalty = self.rw1['w_step'] * np.log(self.current_step + 1) / np.log(self.max_steps + 1)
        reward = self.rw1['w_feature'] * r_feature + step_penalty

        terminated = False
        if action == self.stop_action:
            error = abs(new_z - self.z_flat_true)
            if error < self.focus_threshold:
                reward += self.rw1['w_stop']
            else:
                reward -= self.rw1['w_stop'] * 0.5

            # 记录Z_flat并切换到Phase 2（不终止episode）
            self.z_flat_found = new_z
            self._switch_to_phase2()

        self.prev_feat_dist = curr_feat_dist
        return reward, terminated

    def _step_phase2(self, action, new_z):
        """Phase 2: 找Z_top（基于SSV引导）"""
        new_ssv = self._get_ssv_at_z(new_z)

        # r_ssv: SSV变化量
        if self.prev_ssv is not None:
            delta_ssv = (new_ssv - self.prev_ssv) / (self.ssv_max + 1e-8)
        else:
            delta_ssv = 0
        reward = self.rw2['w_ssv'] * delta_ssv

        # r_direction: 根据当前位置相对Z_top的方向动态调整
        dz = self.actions_um[action]
        dist_to_top = new_z - self.z_top_true
        if dist_to_top < 0:
            # 当前在Z_top下方，向上移动正确
            if dz > 0:
                reward += self.rw2['w_direction']
            elif dz < 0:
                reward -= self.rw2['w_direction'] * 0.5
        else:
            # 当前在Z_top上方或附近，向下微调或停止更合理
            if dz < 0:
                reward += self.rw2['w_direction'] * 0.5
            elif dz > 0:
                reward -= self.rw2['w_direction'] * 0.3

        # r_step: 对数递增惩罚（与Phase 1一致）
        step_penalty = self.rw2['w_step'] * np.log(self.current_step + 1) / np.log(self.max_steps + 1)
        reward += step_penalty

        terminated = False
        if action == self.stop_action:
            error_top = abs(new_z - self.z_top_true)
            if error_top < self.top_threshold:
                reward += self.rw2['w_stop_top']
            else:
                reward -= self.rw2['w_stop_top'] * 0.3
            terminated = True

        self.prev_ssv = new_ssv
        return reward, terminated

    def _switch_to_phase2(self):
        """从Phase 1切换到Phase 2"""
        self.phase = 2
        self.current_step = 0  # 重置Phase内步数
        self.prev_ssv = self._get_ssv_at_z(self.current_z)

    def _make_info(self, phase_switched=False):
        return {
            'z_position': self.current_z,
            'phase': self.phase,
            'phase_switched': phase_switched,
            'z_flat_true': self.z_flat_true,
            'z_top_true': self.z_top_true,
            'z_flat_found': self.z_flat_found,
            'error_flat': abs((self.z_flat_found or self.current_z) - self.z_flat_true),
            'error_top': abs(self.current_z - self.z_top_true) if self.phase == 2 else None,
            'step': self.current_step,
            'total_steps': self.total_steps
        }

    def set_init_range(self, z_range: tuple):
        self.init_range = z_range
