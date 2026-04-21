"""
阶段二：Mamba课程RL训练脚本
使用预训练PI-CL编码器的特征空间进行自动对焦策略学习
"""
import os
import sys
import time
import yaml
import argparse
import numpy as np
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from models.encoder import PICLEncoder
from envs.autofocus_env import AutoFocusEnv
from agents.dqn_agent import DQNAgent
from agents.curriculum import CurriculumScheduler
from data.zstack_dataset import ZStackSequenceDataset


def load_pretrained_encoder(config, device):
    """加载预训练的PI-CL编码器（冻结权重）"""
    picl_cfg = config['picl']
    ckpt_path = Path(config['paths']['checkpoint_dir']) / 'picl_best.pth'

    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'],
        feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'],
        pretrained=False
    ).to(device)

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
        print(f"加载预训练编码器: {ckpt_path}")
    else:
        print(f"警告: 未找到预训练编码器 {ckpt_path}，使用随机初始化")

    # 冻结编码器权重
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    return encoder


def create_env_from_sample(sample, encoder, config, device, init_range=None):
    """从Z-stack样本创建环境"""
    rl_cfg = config['rl']

    images = sample['images'].numpy()  # (N_z, 1, H, W)
    z_positions = sample['z_positions'].numpy()
    focus_index = sample['focus_index']

    env = AutoFocusEnv(
        z_stack_images=images,
        z_positions=z_positions,
        focus_index=focus_index,
        encoder=encoder,
        feature_dim=config['picl']['feature_dim'],
        actions_um=rl_cfg['actions'],
        reward_weights=rl_cfg['reward'],
        focus_threshold=rl_cfg['reward']['focus_threshold'],
        max_steps=rl_cfg['max_steps_per_episode'],
        device=str(device),
        init_range=init_range
    )
    return env


def main(args):
    # ---------- 加载配置 ----------
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    rl_cfg = config['rl']
    cur_cfg = rl_cfg['curriculum']
    mamba_cfg = rl_cfg['mamba']
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    print(f"设备: {device}")

    # ---------- 目录 ----------
    ckpt_dir = Path(config['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(config['paths']['log_dir']) / 'rl'
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))

    # ---------- 加载PI-CL编码器 ----------
    encoder = load_pretrained_encoder(config, device)

    # ---------- 加载Z-stack数据 ----------
    data_dir = config['paths']['synthetic_dir']
    dataset = ZStackSequenceDataset(data_dir, patch_size=config['data']['patch_size'])
    print(f"加载 {len(dataset)} 个Z-stack样本")

    # ---------- 创建Agent ----------
    agent = DQNAgent(
        obs_dim=config['picl']['feature_dim'],
        num_actions=len(rl_cfg['actions']),
        d_model=mamba_cfg['d_model'],
        d_state=mamba_cfg['d_state'],
        d_conv=mamba_cfg['d_conv'],
        expand=mamba_cfg['expand'],
        num_layers=mamba_cfg['num_layers'],
        gamma=rl_cfg['gamma'],
        lr=rl_cfg['lr'],
        buffer_size=rl_cfg['buffer_size'],
        seq_len=rl_cfg['seq_len'],
        batch_size=rl_cfg['batch_size'],
        target_update_freq=rl_cfg['target_update_freq'],
        epsilon_start=rl_cfg['epsilon_start'],
        epsilon_end=rl_cfg['epsilon_end'],
        epsilon_decay=rl_cfg['epsilon_decay'],
        device=str(device)
    )

    # ---------- 课程调度器 ----------
    scheduler = CurriculumScheduler(
        stage1_episodes=cur_cfg['stage1_episodes'],
        stage2_episodes=cur_cfg['stage2_episodes'],
        stage3_episodes=cur_cfg['stage3_episodes'],
        stage1_range=tuple(cur_cfg['stage1_range']),
        stage2_range=tuple(cur_cfg['stage2_range']),
        stage3_range=tuple(cur_cfg['stage3_range'])
    )

    # ---------- 训练循环 ----------
    max_episodes = rl_cfg['max_episodes']
    episode_rewards = []
    episode_steps = []
    episode_errors = []
    best_avg_reward = -float('inf')

    print(f"\n开始RL训练，共 {max_episodes} episodes...")
    print(f"动作空间: {rl_cfg['actions']} μm")

    for ep in range(max_episodes):
        t0 = time.time()

        # 课程学习：获取当前阶段的初始z范围
        init_range = scheduler.get_current_range(ep)

        # 随机选择Z-stack样本
        sample_idx = np.random.randint(0, len(dataset))
        sample = dataset[sample_idx]

        # 创建环境
        env = create_env_from_sample(sample, encoder, config, device, init_range)

        # 运行一个episode
        obs, info = env.reset()
        agent.begin_episode(obs)

        obs_history = [obs]
        action_history = []
        total_reward = 0
        steps = 0

        update_info = {'loss': 0.0, 'q_mean': 0.0}
        done = False
        while not done:
            # 选择动作
            epsilon = agent.get_epsilon() * scheduler.get_epsilon_scale(ep)
            action = agent.select_action(obs_history, action_history, epsilon)

            # 环境交互
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # 记录
            agent.step_record(next_obs, action, reward, done)
            obs_history.append(next_obs)
            action_history.append(action)
            total_reward += reward
            steps += 1

            obs = next_obs

        # Episode结束，将完整episode存入replay buffer
        agent.end_episode()
        final_error = info['error']

        # DQN更新：每个episode内按步数多次更新，确保训练效率
        num_updates = max(1, steps)
        for _ in range(num_updates):
            if agent.replay_buffer.is_ready(agent.batch_size):
                info_step = agent.update()
                update_info['loss'] = info_step['loss']
                update_info['q_mean'] = info_step['q_mean']

        # 记录结果
        success = final_error < config['rl']['reward']['focus_threshold']
        scheduler.report_result(success)

        # 自适应课程晋级：性能达标时提前进入下一阶段
        if scheduler.should_promote():
            scheduler.current_stage = min(scheduler.current_stage + 1,
                                          len(scheduler.stages) - 1)
            scheduler.recent_successes.clear()
            print(f"  >> 自适应晋级到阶段: {scheduler.get_stage_name()}")

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        episode_errors.append(final_error)

        # TensorBoard日志
        writer.add_scalar('Episode/reward', total_reward, ep)
        writer.add_scalar('Episode/steps', steps, ep)
        writer.add_scalar('Episode/final_error', final_error, ep)
        writer.add_scalar('Episode/epsilon', agent.get_epsilon(), ep)
        writer.add_scalar('Episode/success', float(success), ep)
        writer.add_scalar('Train/loss', update_info['loss'], ep)
        writer.add_scalar('Train/q_mean', update_info['q_mean'], ep)
        writer.add_scalar('Curriculum/stage', scheduler.current_stage, ep)

        # 打印进度
        if (ep + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_steps = np.mean(episode_steps[-100:])
            avg_error = np.mean(episode_errors[-100:])
            sr = np.mean([e < config['rl']['reward']['focus_threshold']
                          for e in episode_errors[-100:]])
            elapsed = time.time() - t0

            print(f"Episode {ep + 1:5d}/{max_episodes} | "
                  f"Stage: {scheduler.get_stage_name():6s} | "
                  f"R: {avg_reward:7.2f} | Steps: {avg_steps:4.1f} | "
                  f"Error: {avg_error:5.2f}μm | SR: {sr:.2%} | "
                  f"ε: {agent.get_epsilon():.3f} | "
                  f"Loss: {update_info['loss']:.4f}")

            writer.add_scalar('Avg/reward_100', avg_reward, ep)
            writer.add_scalar('Avg/error_100', avg_error, ep)
            writer.add_scalar('Avg/success_rate_100', sr, ep)

            # 保存最优模型
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                agent.save(str(ckpt_dir / 'rl_best.pth'))

        # 定期保存
        if (ep + 1) % 1000 == 0:
            agent.save(str(ckpt_dir / f'rl_episode{ep + 1}.pth'))

    writer.close()
    agent.save(str(ckpt_dir / 'rl_final.pth'))

    print(f"\nRL训练完成！")
    print(f"最优平均奖励: {best_avg_reward:.2f}")
    print(f"模型已保存至: {ckpt_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mamba课程RL训练")
    parser.add_argument("--config", default="config/default.yaml",
                        help="配置文件路径")
    args = parser.parse_args()
    main(args)
