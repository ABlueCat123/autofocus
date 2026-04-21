"""
序列经验回放缓冲区
存储对焦历史序列片段，支持序列采样
"""
import numpy as np
from collections import deque
from typing import List, Tuple


class SequenceReplayBuffer:
    """
    序列经验回放缓冲区

    与标准回放缓冲区不同，存储的是完整的episode序列片段，
    支持Mamba序列模型的训练。

    存储格式:
        每条经验是一个序列片段:
            obs_seq: (L, obs_dim) 观测序列
            action_seq: (L,) 动作序列
            reward_seq: (L,) 奖励序列
            next_obs: (obs_dim,) 序列末尾的下一个观测
            done: bool 序列末尾是否终止
    """

    def __init__(self, capacity: int = 100000, seq_len: int = 20):
        """
        参数:
            capacity: 缓冲区容量（序列片段数）
            seq_len: 序列片段长度
        """
        self.capacity = capacity
        self.seq_len = seq_len
        self.buffer = deque(maxlen=capacity)

    def push_episode(self, episode: dict):
        """
        将一个完整episode切分为序列片段并存入缓冲区

        参数:
            episode: {
                'observations': list of (obs_dim,) arrays,
                'actions': list of int,
                'rewards': list of float,
                'dones': list of bool
            }
        """
        obs_list = episode['observations']
        act_list = episode['actions']
        rew_list = episode['rewards']
        done_list = episode['dones']

        ep_len = len(act_list)
        if ep_len == 0:
            return

        # 滑动窗口切分序列片段
        for start in range(ep_len):
            end = min(start + self.seq_len, ep_len)
            seq_length = end - start

            obs_seq = np.array(obs_list[start:end + 1])  # 包含next_obs
            action_seq = np.array(act_list[start:end])
            reward_seq = np.array(rew_list[start:end])
            done = done_list[end - 1]

            # 填充到固定长度（如果序列不足seq_len）
            obs_dim = obs_seq.shape[1]
            if seq_length < self.seq_len:
                pad_len = self.seq_len - seq_length
                obs_pad = np.zeros((pad_len, obs_dim), dtype=np.float32)
                act_pad = np.zeros(pad_len, dtype=np.int64)
                rew_pad = np.zeros(pad_len, dtype=np.float32)

                # 左填充（历史在前）
                obs_seq_padded = np.concatenate([obs_pad, obs_seq[:-1]], axis=0)
                next_obs = obs_seq[-1]
                action_seq = np.concatenate([act_pad, action_seq])
                reward_seq = np.concatenate([rew_pad, reward_seq])
                mask = np.concatenate([np.zeros(pad_len), np.ones(seq_length)])
            else:
                obs_seq_padded = obs_seq[:-1]  # 去掉最后一个（next_obs）
                next_obs = obs_seq[-1]
                mask = np.ones(self.seq_len)

            self.buffer.append({
                'obs_seq': obs_seq_padded.astype(np.float32),
                'action_seq': action_seq.astype(np.int64),
                'reward_seq': reward_seq.astype(np.float32),
                'next_obs': next_obs.astype(np.float32),
                'done': done,
                'mask': mask.astype(np.float32),
                'valid_len': seq_length  # 记录有效长度，用于SSM causal mask
            })

    def sample(self, batch_size: int) -> dict:
        """
        随机采样一个batch的序列片段

        参数:
            batch_size: 批大小
        返回:
            dict: {
                'obs_seq': (B, L, obs_dim),
                'action_seq': (B, L),
                'reward_seq': (B, L),
                'next_obs': (B, obs_dim),
                'done': (B,),
                'mask': (B, L)
            }
        """
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        return {
            'obs_seq': np.stack([b['obs_seq'] for b in batch]),
            'action_seq': np.stack([b['action_seq'] for b in batch]),
            'reward_seq': np.stack([b['reward_seq'] for b in batch]),
            'next_obs': np.stack([b['next_obs'] for b in batch]),
            'done': np.array([b['done'] for b in batch], dtype=np.float32),
            'mask': np.stack([b['mask'] for b in batch])
        }

    def __len__(self):
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        """检查缓冲区是否有足够数据进行采样"""
        return len(self.buffer) >= batch_size
