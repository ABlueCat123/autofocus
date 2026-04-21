"""
双目标Mamba RL训练脚本
训练Agent在不平组织上同时定位Z_flat和Z_top
"""
import os
import time
import yaml
import argparse
import numpy as np
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from models.encoder import PICLEncoder
from models.uniformity_head import UniformityHead
from envs.dual_autofocus_env import DualAutoFocusEnv
from agents.dqn_agent import DQNAgent
from agents.curriculum import CurriculumScheduler
from data.zstack_dataset import ZStackSequenceDataset


def load_models(config, device):
    """加载预训练的编码器和均匀性头"""
    picl_cfg = config['picl']
    ckpt_dir = Path(config['paths']['checkpoint_dir'])

    # 编码器
    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'],
        feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'],
        pretrained=False
    ).to(device)

    ckpt = ckpt_dir / 'picl_best.pth'
    if ckpt.exists():
        encoder.load_state_dict(torch.load(ckpt, map_location=device)['encoder_state_dict'])
        print(f"加载编码器: {ckpt}")
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # 均匀性头
    dual_cfg = config['dual_focus']['uniformity']
    uniformity_head = UniformityHead(
        feature_dim=picl_cfg['feature_dim'],
        hidden_dim=dual_cfg['hidden_dim']
    ).to(device)

    ckpt_u = ckpt_dir / 'uniformity_best.pth'
    if ckpt_u.exists():
        uniformity_head.load_state_dict(
            torch.load(ckpt_u, map_location=device)['uniformity_head_state_dict']
        )
        print(f"加载均匀性头: {ckpt_u}")
    uniformity_head.eval()
    for p in uniformity_head.parameters():
        p.requires_grad = False

    return encoder, uniformity_head


def create_dual_env(sample_data, encoder, uniformity_head, config, device,
                    init_range=None):
    """从Z-stack数据创建双目标环境"""
    rl_cfg = config['rl']
    dual_cfg = config['dual_focus']

    images = sample_data['images']
    if isinstance(images, torch.Tensor):
        images = images.numpy()
    # 确保 (N_z, 1, H, W)
    if images.ndim == 3:
        images = images[:, np.newaxis, :, :]

    z_positions = sample_data['z_positions']
    if isinstance(z_positions, torch.Tensor):
        z_positions = z_positions.numpy()

    # 获取双目标索引
    focus_flat = int(sample_data.get('focus_index_flat',
                                      sample_data.get('focus_index', len(z_positions) // 2)))
    focus_top = int(sample_data.get('focus_index_top', focus_flat))

    ssv_curve = sample_data.get('ssv_curve', np.zeros(len(z_positions)))
    if isinstance(ssv_curve, torch.Tensor):
        ssv_curve = ssv_curve.numpy()

    env = DualAutoFocusEnv(
        z_stack_images=images,
        z_positions=z_positions,
        focus_index_flat=focus_flat,
        focus_index_top=focus_top,
        ssv_curve=ssv_curve,
        encoder=encoder,
        uniformity_head=uniformity_head,
        feature_dim=config['picl']['feature_dim'],
        actions_um=rl_cfg['actions'],
        reward_weights_p1=rl_cfg['reward'],
        reward_weights_p2=dual_cfg['reward_phase2'],
        focus_threshold=rl_cfg['reward']['focus_threshold'],
        top_threshold=dual_cfg['reward_phase2']['top_threshold'],
        max_steps=rl_cfg['max_steps_per_episode'],
        device=str(device),
        init_range=init_range
    )
    return env


def load_mixed_dataset(config):
    """加载混合数据集（支持双目标字段）"""
    data_dir = Path(config['paths']['synthetic_dir'])
    files = sorted(data_dir.glob("*.npz"))

    samples = []
    for f in files:
        data = dict(np.load(f, allow_pickle=True))
        samples.append(data)

    print(f"加载 {len(samples)} 个Z-stack样本")
    n_uneven = sum(1 for s in samples if not s.get('is_flat', True))
    print(f"  其中平坦: {len(samples) - n_uneven}, 不平: {n_uneven}")
    return samples


def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    rl_cfg = config['rl']
    mamba_cfg = rl_cfg['mamba']
    cur_cfg = rl_cfg['curriculum']
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    print(f"设备: {device}")

    # ---------- 目录 ----------
    ckpt_dir = Path(config['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(config['paths']['log_dir']) / 'dual_rl'
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))

    # ---------- 加载模型 ----------
    encoder, uniformity_head = load_models(config, device)

    # ---------- 加载数据 ----------
    samples = load_mixed_dataset(config)

    # ---------- 创建Agent（obs_dim=514: 512特征+1均匀性+1阶段标志）----------
    obs_dim = config['picl']['feature_dim'] + 2
    agent = DQNAgent(
        obs_dim=obs_dim,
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
    ep_rewards, ep_steps, ep_errors_flat, ep_errors_top = [], [], [], []
    best_avg_reward = -float('inf')

    print(f"\n开始双目标RL训练，共 {max_episodes} episodes...")

    for ep in range(max_episodes):
        init_range = scheduler.get_current_range(ep)

        # 随机选择样本
        sample = samples[np.random.randint(len(samples))]

        # 创建环境
        env = create_dual_env(sample, encoder, uniformity_head, config, device,
                              init_range)

        # 运行episode
        obs, info = env.reset()
        agent.begin_episode(obs)

        obs_history = [obs]
        action_history = []
        total_reward = 0

        update_info = {'loss': 0.0, 'q_mean': 0.0}
        done = False
        while not done:
            epsilon = agent.get_epsilon() * scheduler.get_epsilon_scale(ep)
            action = agent.select_action(obs_history, action_history, epsilon)

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.step_record(next_obs, action, reward, done)
            obs_history.append(next_obs)
            action_history.append(action)
            total_reward += reward
            obs = next_obs

        agent.end_episode()
        # 每个episode内按步数多次更新
        num_updates = max(1, len(action_history))
        for _ in range(num_updates):
            if agent.replay_buffer.is_ready(agent.batch_size):
                info_step = agent.update()
                update_info['loss'] = info_step['loss']
                update_info['q_mean'] = info_step['q_mean']

        # 记录结果
        error_flat = info.get('error_flat', 0)
        error_top = info.get('error_top', 0) or 0
        total_steps = info.get('total_steps', 0)

        success_flat = error_flat < config['rl']['reward']['focus_threshold']
        success_top = error_top < config['dual_focus']['reward_phase2']['top_threshold']
        scheduler.report_result(success_flat and success_top)

        # 自适应课程晋级
        if scheduler.should_promote():
            scheduler.current_stage = min(scheduler.current_stage + 1,
                                          len(scheduler.stages) - 1)
            scheduler.recent_successes.clear()
            print(f"  >> 自适应晋级到阶段: {scheduler.get_stage_name()}")

        ep_rewards.append(total_reward)
        ep_steps.append(total_steps)
        ep_errors_flat.append(error_flat)
        ep_errors_top.append(error_top)

        # 日志
        writer.add_scalar('Episode/reward', total_reward, ep)
        writer.add_scalar('Episode/total_steps', total_steps, ep)
        writer.add_scalar('Episode/error_flat', error_flat, ep)
        writer.add_scalar('Episode/error_top', error_top, ep)
        writer.add_scalar('Episode/success_flat', float(success_flat), ep)
        writer.add_scalar('Episode/success_top', float(success_top), ep)

        if (ep + 1) % 100 == 0:
            avg_r = np.mean(ep_rewards[-100:])
            avg_s = np.mean(ep_steps[-100:])
            sr_flat = np.mean([e < config['rl']['reward']['focus_threshold']
                               for e in ep_errors_flat[-100:]])
            sr_top = np.mean([e < config['dual_focus']['reward_phase2']['top_threshold']
                              for e in ep_errors_top[-100:]])
            sr_dual = np.mean([
                ef < config['rl']['reward']['focus_threshold'] and
                et < config['dual_focus']['reward_phase2']['top_threshold']
                for ef, et in zip(ep_errors_flat[-100:], ep_errors_top[-100:])
            ])

            print(f"Ep {ep + 1:5d}/{max_episodes} | "
                  f"{scheduler.get_stage_name():6s} | "
                  f"R:{avg_r:7.2f} | Steps:{avg_s:4.1f} | "
                  f"SR_flat:{sr_flat:.0%} SR_top:{sr_top:.0%} SR_dual:{sr_dual:.0%} | "
                  f"ε:{agent.get_epsilon():.3f}")

            if avg_r > best_avg_reward:
                best_avg_reward = avg_r
                agent.save(str(ckpt_dir / 'dual_rl_best.pth'))

        if (ep + 1) % 1000 == 0:
            agent.save(str(ckpt_dir / f'dual_rl_ep{ep + 1}.pth'))

    writer.close()
    agent.save(str(ckpt_dir / 'dual_rl_final.pth'))
    print(f"\n双目标RL训练完成！模型保存至: {ckpt_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="双目标Mamba RL训练")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    main(args)
