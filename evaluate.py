"""
评估脚本：测试训练好的PI-CL + Mamba RL自动对焦系统
计算 SR, PR, AS, CSR, RMSE 等指标
"""
import os
import yaml
import argparse
import numpy as np
import torch
from pathlib import Path

from models.encoder import PICLEncoder
from envs.autofocus_env import AutoFocusEnv
from agents.dqn_agent import DQNAgent
from data.zstack_dataset import ZStackSequenceDataset
from utils.metrics import compute_all_metrics, cumulative_success_rate


def evaluate_agent(agent, encoder, dataset, config, device,
                   num_episodes=500, verbose=True):
    """
    评估RL Agent的对焦性能

    参数:
        agent: 训练好的DQNAgent
        encoder: PI-CL编码器
        dataset: Z-stack数据集
        config: 配置字典
        device: 计算设备
        num_episodes: 评估episode数
        verbose: 是否打印详细信息
    返回:
        metrics: 评估指标字典
        details: 每个episode的详细结果
    """
    rl_cfg = config['rl']
    eval_cfg = config['eval']

    final_errors = []
    step_counts = []
    trajectories = []      # 对焦轨迹
    errors_per_step = []   # 每步的误差（用于CSR）

    for ep in range(num_episodes):
        # 随机选择样本
        sample_idx = np.random.randint(0, len(dataset))
        sample = dataset[sample_idx]

        # 创建环境
        env = AutoFocusEnv(
            z_stack_images=sample['images'].numpy(),
            z_positions=sample['z_positions'].numpy(),
            focus_index=sample['focus_index'],
            encoder=encoder,
            feature_dim=config['picl']['feature_dim'],
            actions_um=rl_cfg['actions'],
            reward_weights=rl_cfg['reward'],
            max_steps=rl_cfg['max_steps_per_episode'],
            device=str(device)
        )

        # 运行episode（贪心策略，ε=0）
        obs, info = env.reset()
        obs_history = [obs]
        action_history = []
        trajectory = [info['z_position']]
        ep_errors = [info['error']]

        done = False
        steps = 0
        while not done:
            action = agent.select_action(obs_history, action_history, epsilon=0.0)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            obs_history.append(next_obs)
            action_history.append(action)
            trajectory.append(info['z_position'])
            ep_errors.append(info['error'])
            steps += 1

            obs = next_obs

        final_errors.append(info['error'])
        step_counts.append(steps)
        trajectories.append(trajectory)

        # 填充到max_steps长度
        max_steps = rl_cfg['max_steps_per_episode']
        padded_errors = ep_errors + [ep_errors[-1]] * (max_steps + 1 - len(ep_errors))
        errors_per_step.append(padded_errors[:max_steps + 1])

    final_errors = np.array(final_errors)
    step_counts = np.array(step_counts)
    errors_per_step_arr = np.array(errors_per_step)

    # 计算指标
    metrics = compute_all_metrics(
        final_errors, step_counts,
        success_threshold=eval_cfg['success_threshold'],
        precision_threshold=eval_cfg['precision_threshold']
    )

    # 累积成功率曲线
    csr = cumulative_success_rate(errors_per_step_arr,
                                  threshold=eval_cfg['success_threshold'])
    metrics['CSR'] = csr

    if verbose:
        print("\n" + "=" * 50)
        print("评估结果")
        print("=" * 50)
        print(f"  成功率 SR (@{eval_cfg['success_threshold']}μm):  {metrics['SR']:.2%}")
        print(f"  精确率 PR (@{eval_cfg['precision_threshold']}μm): {metrics['PR']:.2%}")
        print(f"  平均步数 AS:                    {metrics['AS']:.2f}")
        print(f"  RMSE:                          {metrics['RMSE']:.3f} μm")
        print(f"  CSR@5步:                       {csr[min(5, len(csr) - 1)]:.2%}")
        print(f"  CSR@10步:                      {csr[min(10, len(csr) - 1)]:.2%}")
        print("=" * 50)

    details = {
        'final_errors': final_errors,
        'step_counts': step_counts,
        'trajectories': trajectories,
        'errors_per_step': errors_per_step_arr
    }

    return metrics, details


def evaluate_baselines(encoder, dataset, config, device, num_episodes=200):
    """
    评估消融基线：不同序列模型的对比

    基线:
        1. MLP（无历史）: 仅用当前观测做决策
        2. Random: 随机动作
    """
    rl_cfg = config['rl']
    eval_cfg = config['eval']
    results = {}

    # ---------- 随机基线 ----------
    random_errors = []
    random_steps = []

    for ep in range(num_episodes):
        sample_idx = np.random.randint(0, len(dataset))
        sample = dataset[sample_idx]

        env = AutoFocusEnv(
            z_stack_images=sample['images'].numpy(),
            z_positions=sample['z_positions'].numpy(),
            focus_index=sample['focus_index'],
            encoder=encoder,
            feature_dim=config['picl']['feature_dim'],
            actions_um=rl_cfg['actions'],
            reward_weights=rl_cfg['reward'],
            max_steps=rl_cfg['max_steps_per_episode'],
            device=str(device)
        )

        obs, info = env.reset()
        done = False
        steps = 0
        while not done:
            action = np.random.randint(0, len(rl_cfg['actions']))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

        random_errors.append(info['error'])
        random_steps.append(steps)

    results['Random'] = compute_all_metrics(
        np.array(random_errors), np.array(random_steps),
        eval_cfg['success_threshold'], eval_cfg['precision_threshold']
    )

    print("\n--- 基线对比 ---")
    for name, m in results.items():
        print(f"{name:10s}: SR={m['SR']:.2%}, AS={m['AS']:.1f}, "
              f"RMSE={m['RMSE']:.3f}μm")

    return results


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

    ckpt_path = Path(config['paths']['checkpoint_dir']) / 'picl_best.pth'
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # 加载Agent
    rl_cfg = config['rl']
    mamba_cfg = rl_cfg['mamba']
    agent = DQNAgent(
        obs_dim=picl_cfg['feature_dim'],
        num_actions=len(rl_cfg['actions']),
        d_model=mamba_cfg['d_model'],
        d_state=mamba_cfg['d_state'],
        d_conv=mamba_cfg['d_conv'],
        expand=mamba_cfg['expand'],
        num_layers=mamba_cfg['num_layers'],
        device=str(device)
    )

    rl_ckpt_path = Path(config['paths']['checkpoint_dir']) / 'rl_best.pth'
    if rl_ckpt_path.exists():
        agent.load(str(rl_ckpt_path))
        print(f"加载RL模型: {rl_ckpt_path}")
    else:
        print(f"警告: 未找到RL模型 {rl_ckpt_path}，使用随机初始化")

    # 加载数据
    dataset = ZStackSequenceDataset(
        config['paths']['synthetic_dir'],
        patch_size=config['data']['patch_size']
    )

    # 评估
    metrics, details = evaluate_agent(
        agent, encoder, dataset, config, device,
        num_episodes=config['eval']['num_episodes']
    )

    # 基线对比
    if args.baselines:
        evaluate_baselines(encoder, dataset, config, device, num_episodes=200)

    # 保存结果
    fig_dir = Path(config['paths']['figure_dir'])
    fig_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        fig_dir / 'eval_results.npz',
        final_errors=details['final_errors'],
        step_counts=details['step_counts'],
        csr=metrics['CSR']
    )
    print(f"\n评估结果已保存至: {fig_dir / 'eval_results.npz'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估自动对焦系统")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--baselines", action="store_true",
                        help="是否评估基线对比")
    args = parser.parse_args()
    main(args)
