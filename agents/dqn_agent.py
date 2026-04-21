"""
Double DQN Agent + Mamba + 课程学习
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import copy

from models.q_network import MambaQNetwork
from agents.replay_buffer import SequenceReplayBuffer
from agents.curriculum import CurriculumScheduler


class DQNAgent:
    """
    Double DQN Agent

    特点:
        1. 使用Mamba序列Q网络处理对焦历史
        2. Double DQN: 用在线网络选动作，用目标网络估值
        3. 序列经验回放: 存储和采样序列片段
        4. 课程学习: 逐步增大初始离焦范围
        5. ε-greedy探索，线性衰减
    """

    def __init__(self, obs_dim: int = 512, num_actions: int = 9,
                 d_model: int = 128, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, num_layers: int = 2,
                 gamma: float = 0.99, lr: float = 5e-4,
                 buffer_size: int = 100000, seq_len: int = 20,
                 batch_size: int = 32,
                 target_update_freq: int = 500,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: int = 5000,
                 n_step: int = 3,
                 device: str = 'cpu'):
        """
        参数:
            obs_dim: 观测维度（PI-CL特征维度）
            num_actions: 动作数量
            d_model, d_state, d_conv, expand, num_layers: Mamba参数
            gamma: 折扣因子
            lr: 学习率
            buffer_size: 回放缓冲区大小
            seq_len: 序列片段长度
            batch_size: 训练批大小
            target_update_freq: 目标网络更新频率（步）
            epsilon_start/end/decay: ε-greedy参数
            n_step: multi-step return 的步数
            device: 计算设备
        """
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)
        self.seq_len = seq_len
        self.n_step = n_step

        # 动态确定 stop_action 索引（0μm 动作）
        # 默认动作列表中 0 对应 STOP
        self.stop_action_idx = num_actions // 2

        # ε-greedy参数
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        # 在线Q网络
        self.q_network = MambaQNetwork(
            obs_dim=obs_dim, num_actions=num_actions,
            d_model=d_model, d_state=d_state, d_conv=d_conv,
            expand=expand, num_layers=num_layers
        ).to(self.device)

        # 目标Q网络（延迟更新）
        self.target_network = copy.deepcopy(self.q_network)
        self.target_network.eval()
        for p in self.target_network.parameters():
            p.requires_grad = False

        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        # 经验回放
        self.replay_buffer = SequenceReplayBuffer(capacity=buffer_size,
                                                   seq_len=seq_len)

        # Episode历史缓存
        self._episode_obs = []
        self._episode_actions = []
        self._episode_rewards = []
        self._episode_dones = []

        self.update_count = 0

    def get_epsilon(self) -> float:
        """计算当前ε值（线性衰减）"""
        eps = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
              max(0, 1 - self.steps_done / self.epsilon_decay)
        return eps

    def select_action(self, obs_history: list, action_history: list,
                      epsilon: float = None) -> int:
        """
        ε-greedy动作选择

        参数:
            obs_history: 当前episode的观测历史 [obs_1, ..., obs_t]
            action_history: 当前episode的动作历史 [a_1, ..., a_{t-1}]
            epsilon: 指定ε值，None则使用自动衰减
        返回:
            action: 动作索引
        """
        if epsilon is None:
            epsilon = self.get_epsilon()

        if np.random.random() < epsilon:
            return np.random.randint(0, self.num_actions)

        # 构造序列输入
        obs_seq = np.array(obs_history[-self.seq_len:], dtype=np.float32)
        L = len(obs_seq)

        obs_tensor = torch.from_numpy(obs_seq).unsqueeze(0).to(self.device)  # (1, L, obs_dim)

        if len(action_history) > 0 and L > 1:
            # 取最近的 L-1 个动作（对齐: obs[i] 对应 action[i-1]）
            act_seq = np.array(action_history[-(L - 1):], dtype=np.int64)
            # 第一个obs没有前序动作，用STOP动作作为占位
            stop_idx = self.stop_action_idx
            act_padded = np.full(L, stop_idx, dtype=np.int64)
            # 右对齐填入真实动作
            act_padded[L - len(act_seq):] = act_seq
            act_tensor = torch.from_numpy(act_padded).unsqueeze(0).to(self.device)
        else:
            act_tensor = None

        with torch.no_grad():
            q_values = self.q_network(obs_tensor, act_tensor)  # (1, num_actions)
            action = q_values.argmax(dim=-1).item()

        return action

    def begin_episode(self, initial_obs: np.ndarray):
        """开始新episode"""
        self._episode_obs = [initial_obs]
        self._episode_actions = []
        self._episode_rewards = []
        self._episode_dones = []

    def step_record(self, obs: np.ndarray, action: int, reward: float,
                    done: bool):
        """记录一步交互"""
        self._episode_actions.append(action)
        self._episode_rewards.append(reward)
        self._episode_dones.append(done)
        self._episode_obs.append(obs)
        self.steps_done += 1

    def end_episode(self):
        """结束episode，将数据存入回放缓冲区"""
        if len(self._episode_actions) > 0:
            episode = {
                'observations': self._episode_obs,
                'actions': self._episode_actions,
                'rewards': self._episode_rewards,
                'dones': self._episode_dones
            }
            self.replay_buffer.push_episode(episode)

    def update(self) -> dict:
        """
        执行一步DQN更新

        返回:
            info: {'loss': float, 'q_mean': float}
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return {'loss': 0.0, 'q_mean': 0.0}

        batch = self.replay_buffer.sample(self.batch_size)

        obs_seq = torch.from_numpy(batch['obs_seq']).to(self.device)
        action_seq = torch.from_numpy(batch['action_seq']).to(self.device)
        reward_seq = torch.from_numpy(batch['reward_seq']).to(self.device)
        next_obs = torch.from_numpy(batch['next_obs']).to(self.device)
        done = torch.from_numpy(batch['done']).to(self.device)
        mask = torch.from_numpy(batch['mask']).to(self.device)  # (B, L) 有效位置掩码

        # ---------- 当前Q值 ----------
        q_values = self.q_network(obs_seq, action_seq, mask=mask)  # (B, num_actions)
        # 取序列最后一个动作对应的Q值
        last_actions = action_seq[:, -1]  # (B,)
        current_q = q_values.gather(1, last_actions.unsqueeze(1)).squeeze(1)  # (B,)

        # ---------- 目标Q值（Double DQN + n-step return）----------
        with torch.no_grad():
            # 构造下一步的序列（左移一步 + 拼接next_obs）
            next_obs_expanded = next_obs.unsqueeze(1)  # (B, 1, obs_dim)
            next_seq = torch.cat([obs_seq[:, 1:, :], next_obs_expanded], dim=1)
            # 下一步动作序列：左移一步 + 用零占位符填充最后一步（未知动作）
            next_act_seq = torch.cat([action_seq[:, 1:],
                                       torch.zeros(action_seq.size(0), 1,
                                                   dtype=action_seq.dtype,
                                                   device=action_seq.device)], dim=1)
            # 下一步mask：左移一步 + 最后一步有效
            next_mask = torch.cat([mask[:, 1:],
                                    torch.ones(mask.size(0), 1,
                                               device=mask.device)], dim=1)

            # 在线网络选动作
            next_q_online = self.q_network(next_seq, next_act_seq, mask=next_mask)
            best_actions = next_q_online.argmax(dim=-1)  # (B,)

            # 目标网络估值
            next_q_target = self.target_network(next_seq, next_act_seq, mask=next_mask)
            target_q = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)

            # n-step return: 累积最后n_step步的奖励
            n = min(self.n_step, reward_seq.size(1))
            n_step_rewards = reward_seq[:, -n:]  # (B, n)
            # 计算折扣累积: Σ γ^i * r_{t+i}
            discounts = torch.pow(self.gamma, torch.arange(n, dtype=torch.float32,
                                                           device=reward_seq.device))
            n_step_return = (n_step_rewards * discounts.unsqueeze(0)).sum(dim=1)  # (B,)
            td_target = n_step_return + (self.gamma ** n) * target_q * (1 - done)

        # ---------- 损失与更新 ----------
        loss = nn.functional.smooth_l1_loss(current_q, td_target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.update_count += 1

        # 更新目标网络
        if self.update_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return {
            'loss': loss.item(),
            'q_mean': current_q.mean().item()
        }

    def save(self, path: str):
        """保存Agent"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps_done': self.steps_done,
            'update_count': self.update_count
        }, path)

    def load(self, path: str):
        """加载Agent"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.steps_done = checkpoint['steps_done']
        self.update_count = checkpoint['update_count']
