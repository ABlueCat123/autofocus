"""
双目标评估脚本
评估Z_flat和Z_top的定位精度，支持两阶段(路径A)和端到端(路径B)两种方法
"""
import os
import yaml
import argparse
import numpy as np
import torch
from pathlib import Path

from models.encoder import PICLEncoder
from models.uniformity_head import UniformityHead
from envs.dual_autofocus_env import DualAutoFocusEnv
from agents.dqn_agent import DQNAgent
from utils.metrics import (find_dual_focus_planes, success_rate,
                           average_steps, rmse)


def evaluate_two_stage(encoder, dataset_samples, config, device,
                       num_episodes=200, verbose=True):
    """
    路径A评估：RL找Z_flat + SSV后处理找Z_top

    参数:
        encoder: PI-CL编码器
        dataset_samples: 样本列表
        config: 配置字典
        device: 计算设备
        num_episodes: 评估数
    返回:
        metrics字典
    """
    from envs.autofocus_env import AutoFocusEnv

    rl_cfg = config['rl']
    mamba_cfg = rl_cfg['mamba']

    # 加载原始RL Agent
    agent = DQNAgent(
        obs_dim=config['picl']['feature_dim'],
        num_actions=len(rl_cfg['actions']),
        d_model=mamba_cfg['d_model'],
        d_state=mamba_cfg['d_state'],
        d_conv=mamba_cfg['d_conv'],
        expand=mamba_cfg['expand'],
        num_layers=mamba_cfg['num_layers'],
        device=str(device)
    )
    ckpt = Path(config['paths']['checkpoint_dir']) / 'rl_best.pth'
    if ckpt.exists():
        agent.load(str(ckpt))

    errors_flat = []
    errors_top = []
    step_counts = []
    dual_successes = []

    for ep in range(min(num_episodes, len(dataset_samples))):
        sample = dataset_samples[ep % len(dataset_samples)]
        images = sample['images']
        if isinstance(images, torch.Tensor):
            images = images.numpy()
        z_positions = sample['z_positions']
        if isinstance(z_positions, torch.Tensor):
            z_positions = z_positions.numpy()

        # 阶段1: RL找Z_flat
        if images.ndim == 3:
            images_4d = images[:, np.newaxis, :, :]
        else:
            images_4d = images
        focus_idx = int(sample.get('focus_index_flat',
                                    sample.get('focus_index', len(z_positions) // 2)))

        env = AutoFocusEnv(
            z_stack_images=images_4d,
            z_positions=z_positions,
            focus_index=focus_idx,
            encoder=encoder,
            feature_dim=config['picl']['feature_dim'],
            actions_um=rl_cfg['actions'],
            reward_weights=rl_cfg['reward'],
            max_steps=rl_cfg['max_steps_per_episode'],
            device=str(device)
        )

        obs, info = env.reset()
        obs_history = [obs]
        action_history = []
        done = False
        steps = 0
        while not done:
            action = agent.select_action(obs_history, action_history, epsilon=0.0)
            next_obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            obs_history.append(next_obs)
            action_history.append(action)
            steps += 1

        z_flat_found = info['z_position']
        error_flat = abs(z_flat_found - float(z_positions[focus_idx]))

        # 阶段2: SSV后处理找Z_top
        if images.ndim == 4:
            images_2d = images[:, 0, :, :]
        else:
            images_2d = images

        dual_result = find_dual_focus_planes(images_2d, z_positions)

        z_top_true = sample.get('z_top', dual_result['z_top'])
        if isinstance(z_top_true, np.ndarray):
            z_top_true = float(z_top_true)
        z_top_found = dual_result['z_top']
        error_top = abs(z_top_found - z_top_true)

        errors_flat.append(error_flat)
        errors_top.append(error_top)
        step_counts.append(steps)

        thresh_flat = config['rl']['reward']['focus_threshold']
        thresh_top = config['dual_focus']['reward_phase2']['top_threshold']
        dual_successes.append(error_flat < thresh_flat and error_top < thresh_top)

    errors_flat = np.array(errors_flat)
    errors_top = np.array(errors_top)
    step_counts = np.array(step_counts)

    thresh_flat = config['rl']['reward']['focus_threshold']
    thresh_top = config['dual_focus']['reward_phase2']['top_threshold']

    metrics = {
        'SR_flat': success_rate(errors_flat, thresh_flat),
        'SR_top': success_rate(errors_top, thresh_top),
        'SR_dual': float(np.mean(dual_successes)),
        'AS_total': average_steps(step_counts),
        'RMSE_flat': rmse(errors_flat),
        'RMSE_top': rmse(errors_top),
    }

    if verbose:
        print("\n" + "=" * 55)
        print("路径A 评估结果（两阶段：RL + SSV后处理）")
        print("=" * 55)
        for k, v in metrics.items():
            if 'SR' in k:
                print(f"  {k:12s}: {v:.2%}")
            else:
                print(f"  {k:12s}: {v:.3f}")
        print("=" * 55)

    return metrics


def evaluate_end_to_end(encoder, uniformity_head, dataset_samples, config,
                        device, num_episodes=200, verbose=True):
    """
    路径B评估：端到端双目标RL

    参数:
        encoder: PI-CL编码器
        uniformity_head: 均匀性头
        dataset_samples: 样本列表
        config: 配置字典
        device: 计算设备
    返回:
        metrics字典
    """
    rl_cfg = config['rl']
    mamba_cfg = rl_cfg['mamba']
    dual_cfg = config['dual_focus']

    obs_dim = config['picl']['feature_dim'] + 2
    agent = DQNAgent(
        obs_dim=obs_dim,
        num_actions=len(rl_cfg['actions']),
        d_model=mamba_cfg['d_model'],
        d_state=mamba_cfg['d_state'],
        d_conv=mamba_cfg['d_conv'],
        expand=mamba_cfg['expand'],
        num_layers=mamba_cfg['num_layers'],
        device=str(device)
    )

    ckpt = Path(config['paths']['checkpoint_dir']) / 'dual_rl_best.pth'
    if ckpt.exists():
        agent.load(str(ckpt))
        print(f"加载双目标RL模型: {ckpt}")

    errors_flat = []
    errors_top = []
    total_steps_list = []

    for ep in range(min(num_episodes, len(dataset_samples))):
        sample = dataset_samples[ep % len(dataset_samples)]

        from train_dual import create_dual_env
        env = create_dual_env(sample, encoder, uniformity_head, config, device)

        obs, info = env.reset()
        obs_history = [obs]
        action_history = []
        done = False

        while not done:
            action = agent.select_action(obs_history, action_history, epsilon=0.0)
            next_obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            obs_history.append(next_obs)
            action_history.append(action)

        errors_flat.append(info.get('error_flat', 0))
        errors_top.append(info.get('error_top', 0) or 0)
        total_steps_list.append(info.get('total_steps', 0))

    errors_flat = np.array(errors_flat)
    errors_top = np.array(errors_top)
    total_steps_arr = np.array(total_steps_list)

    thresh_flat = config['rl']['reward']['focus_threshold']
    thresh_top = dual_cfg['reward_phase2']['top_threshold']

    dual_success = (errors_flat < thresh_flat) & (errors_top < thresh_top)

    metrics = {
        'SR_flat': success_rate(errors_flat, thresh_flat),
        'SR_top': success_rate(errors_top, thresh_top),
        'SR_dual': float(np.mean(dual_success)),
        'AS_total': average_steps(total_steps_arr),
        'RMSE_flat': rmse(errors_flat),
        'RMSE_top': rmse(errors_top),
    }

    if verbose:
        print("\n" + "=" * 55)
        print("路径B 评估结果（端到端双目标RL）")
        print("=" * 55)
        for k, v in metrics.items():
            if 'SR' in k:
                print(f"  {k:12s}: {v:.2%}")
            else:
                print(f"  {k:12s}: {v:.3f}")
        print("=" * 55)

    return metrics


def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    # 加载编码器
    picl_cfg = config['picl']
    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'],
        feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'],
        pretrained=False
    ).to(device)
    ckpt = Path(config['paths']['checkpoint_dir']) / 'picl_best.pth'
    if ckpt.exists():
        encoder.load_state_dict(torch.load(ckpt, map_location=device)['encoder_state_dict'])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # 加载数据
    from train_dual import load_mixed_dataset
    samples = load_mixed_dataset(config)
    num_eps = min(config['eval']['num_episodes'], len(samples))

    if args.method in ['two_stage', 'both']:
        evaluate_two_stage(encoder, samples, config, device, num_eps)

    if args.method in ['end_to_end', 'both']:
        dual_cfg = config['dual_focus']['uniformity']
        uniformity_head = UniformityHead(
            feature_dim=picl_cfg['feature_dim'],
            hidden_dim=dual_cfg['hidden_dim']
        ).to(device)
        ckpt_u = Path(config['paths']['checkpoint_dir']) / 'uniformity_best.pth'
        if ckpt_u.exists():
            uniformity_head.load_state_dict(
                torch.load(ckpt_u, map_location=device)['uniformity_head_state_dict']
            )
        uniformity_head.eval()

        evaluate_end_to_end(encoder, uniformity_head, samples, config,
                            device, num_eps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="双目标评估")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--method", choices=['two_stage', 'end_to_end', 'both'],
                        default='both')
    args = parser.parse_args()
    main(args)
