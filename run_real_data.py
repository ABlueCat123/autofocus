"""
端到端运行脚本：使用真实显微镜数据运行PI-CL + Mamba RL自动对焦系统

步骤:
    1. 预处理真实数据 → npz
    2. 生成补充合成数据
    3. 合并训练数据
    4. PI-CL 预训练
    5. RL 训练
    6. 评估与可视化

使用方法:
    python run_real_data.py                    # 运行全部步骤
    python run_real_data.py --step 1           # 仅运行步骤1
    python run_real_data.py --step 1,2,3       # 运行步骤1-3
    python run_real_data.py --step 4 --epochs 50  # 步骤4，自定义epoch
"""

import os
import sys
import time
import shutil
import argparse
import yaml
import numpy as np
import torch
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

CONFIG_PATH = ROOT / 'config' / 'real_data.yaml'


def load_config():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def step1_preprocess():
    """步骤1: 预处理真实数据"""
    print("\n" + "=" * 60)
    print("步骤 1: 预处理真实显微镜数据")
    print("=" * 60)

    from prepare_real_data import main as preprocess_main
    preprocess_main()


def step2_generate_synthetic(config, num_samples=None):
    """步骤2: 生成补充合成数据"""
    print("\n" + "=" * 60)
    print("步骤 2: 生成补充合成数据")
    print("=" * 60)

    from data.synthetic_generator import generate_dataset

    n = num_samples or config['data']['num_synthetic']
    output_dir = config['paths']['synthetic_dir']

    print(f"生成 {n} 个合成Z-stack样本...")
    generate_dataset(
        output_dir=output_dir,
        num_samples=n,
        config_path=str(CONFIG_PATH),
        seed=config['seed']
    )


def step3_merge_data(config):
    """步骤3: 合并真实 + 合成数据到统一训练目录"""
    print("\n" + "=" * 60)
    print("步骤 3: 合并训练数据")
    print("=" * 60)

    real_dir = Path(config['paths']['real_data_dir'])
    synth_dir = Path(config['paths']['synthetic_dir'])
    merged_dir = Path('data/merged')
    merged_dir.mkdir(parents=True, exist_ok=True)

    # 复制真实数据
    count = 0
    if real_dir.exists():
        for f in sorted(real_dir.glob("*.npz")):
            dst = merged_dir / f"real_{f.name}"
            shutil.copy2(f, dst)
            count += 1
    print(f"  真实数据: {count} 个样本")

    # 复制合成数据
    count2 = 0
    if synth_dir.exists():
        for f in sorted(synth_dir.glob("*.npz")):
            dst = merged_dir / f"synth_{f.name}"
            shutil.copy2(f, dst)
            count2 += 1
    print(f"  合成数据: {count2} 个样本")
    print(f"  合计: {count + count2} 个样本 → {merged_dir}")

    return str(merged_dir)


def step4_picl_train(config, epochs=None):
    """步骤4: PI-CL 预训练"""
    print("\n" + "=" * 60)
    print("步骤 4: PI-CL 预训练")
    print("=" * 60)

    from models.encoder import PICLEncoder
    from models.residual_net import ResidualNet
    from losses.picl_loss import PICLLoss
    from data.zstack_dataset import ZStackDataset
    from torch.utils.data import DataLoader

    picl_cfg = config['picl']
    optics_cfg = config['optics']
    data_cfg = config['data']

    if epochs is not None:
        picl_cfg['epochs'] = epochs

    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    # 创建目录
    ckpt_dir = Path(config['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ===== 数据加载 =====
    # 使用合并后的数据目录
    merged_dir = 'data/merged'
    if not Path(merged_dir).exists():
        merged_dir = config['paths']['synthetic_dir']
        if not Path(merged_dir).exists():
            merged_dir = config['paths']['real_data_dir']

    print(f"数据目录: {merged_dir}")

    try:
        train_dataset = ZStackDataset(
            data_dir=merged_dir,
            patch_size=data_cfg['patch_size'],
            patches_per_image=data_cfg['patches_per_image'],
            delta_z_pos=picl_cfg['delta_z_pos'],
            delta_z_neg_min=picl_cfg['delta_z_neg_min'],
            split='train',
            train_ratio=data_cfg['train_ratio'],
            seed=config['seed']
        )
        val_dataset = ZStackDataset(
            data_dir=merged_dir,
            patch_size=data_cfg['patch_size'],
            patches_per_image=data_cfg['patches_per_image'],
            delta_z_pos=picl_cfg['delta_z_pos'],
            delta_z_neg_min=picl_cfg['delta_z_neg_min'],
            split='val',
            train_ratio=data_cfg['train_ratio'],
            seed=config['seed']
        )
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行步骤1-3生成训练数据")
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=picl_cfg['batch_size'],
        shuffle=True,
        num_workers=data_cfg['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=picl_cfg['batch_size'],
        shuffle=False,
        num_workers=data_cfg['num_workers'],
        pin_memory=True
    )

    print(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

    # ===== 模型 =====
    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'],
        feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'],
        pretrained=True
    ).to(device)

    residual_net = ResidualNet(
        hidden_dim=picl_cfg['residual_hidden']
    ).to(device)

    criterion = PICLLoss(
        residual_net=residual_net,
        alpha1=picl_cfg['alpha1'],
        alpha2=picl_cfg['alpha2'],
        alpha3=picl_cfg['alpha3'],
        temperature=picl_cfg['temperature'],
        mono_margin=picl_cfg['mono_margin'],
        order_margin=picl_cfg['order_margin'],
        wavelength=optics_cfg['wavelength'],
        NA=optics_cfg['NA'],
        n=optics_cfg['n']
    ).to(device)

    params = list(encoder.parameters()) + list(residual_net.parameters())
    optimizer = torch.optim.AdamW(params, lr=picl_cfg['lr'],
                                  weight_decay=picl_cfg['weight_decay'])

    # ===== 训练循环 =====
    best_val_loss = float('inf')
    total_epochs = picl_cfg['epochs']
    print(f"\n开始PI-CL预训练, 共 {total_epochs} epochs...")

    for epoch in range(total_epochs):
        t0 = time.time()

        # 学习率调度
        if epoch < picl_cfg['warmup_epochs']:
            lr = picl_cfg['lr'] * (epoch + 1) / picl_cfg['warmup_epochs']
        else:
            progress = (epoch - picl_cfg['warmup_epochs']) / \
                       max(1, total_epochs - picl_cfg['warmup_epochs'])
            lr = picl_cfg['min_lr'] + 0.5 * (picl_cfg['lr'] - picl_cfg['min_lr']) * \
                 (1 + np.cos(np.pi * progress))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 训练
        encoder.train()
        train_loss = 0
        num_batches = 0
        loss_components = {'contrast': 0, 'mono': 0, 'otf': 0, 'order': 0}

        for batch in train_loader:
            anchor = batch['anchor'].to(device)
            positive = batch['positive'].to(device)
            negative = batch['negative'].to(device)
            z_anchor = batch['z_anchor'].to(device)
            z_pos = batch['z_pos'].to(device)
            z_neg = batch['z_neg'].to(device)
            dz_pos = batch['dz_pos'].to(device)
            dz_neg = batch['dz_neg'].to(device)

            feat_a, proj_a = encoder(anchor)
            feat_p, proj_p = encoder(positive)
            feat_n, proj_n = encoder(negative)

            loss, loss_dict = criterion(
                proj_a, proj_p, proj_n,
                feat_a, feat_p, feat_n,
                z_anchor, z_pos, z_neg,
                dz_pos, dz_neg
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            for k in loss_components:
                loss_components[k] += loss_dict.get(k, 0)
            num_batches += 1

        train_loss /= max(num_batches, 1)

        # 验证
        encoder.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                anchor = batch['anchor'].to(device)
                positive = batch['positive'].to(device)
                negative = batch['negative'].to(device)
                z_anchor = batch['z_anchor'].to(device)
                z_pos = batch['z_pos'].to(device)
                z_neg = batch['z_neg'].to(device)
                dz_pos = batch['dz_pos'].to(device)
                dz_neg = batch['dz_neg'].to(device)

                feat_a, proj_a = encoder(anchor)
                feat_p, proj_p = encoder(positive)
                feat_n, proj_n = encoder(negative)

                loss, _ = criterion(
                    proj_a, proj_p, proj_n,
                    feat_a, feat_p, feat_n,
                    z_anchor, z_pos, z_neg,
                    dz_pos, dz_neg
                )
                val_loss += loss.item()
                val_batches += 1

        val_loss /= max(val_batches, 1)
        elapsed = time.time() - t0

        # 保存最优
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'encoder_state_dict': encoder.state_dict(),
                'residual_net_state_dict': residual_net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config
            }, ckpt_dir / 'picl_best.pth')

        # 打印进度
        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_comp = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
            print(f"Epoch {epoch+1:3d}/{total_epochs} | "
                  f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"LR: {lr:.6f} | Time: {elapsed:.1f}s")
            print(f"  L_con: {avg_comp['contrast']:.4f} | "
                  f"L_mono: {avg_comp['mono']:.4f} | "
                  f"L_otf: {avg_comp['otf']:.4f} | "
                  f"L_order: {avg_comp['order']:.4f}")

    print(f"\nPI-CL预训练完成！最优验证损失: {best_val_loss:.4f}")
    print(f"模型已保存至: {ckpt_dir / 'picl_best.pth'}")


def step5_rl_train(config, max_episodes=None):
    """步骤5: RL训练"""
    print("\n" + "=" * 60)
    print("步骤 5: Mamba RL 训练")
    print("=" * 60)

    from models.encoder import PICLEncoder
    from envs.autofocus_env import AutoFocusEnv
    from agents.dqn_agent import DQNAgent
    from agents.curriculum import CurriculumScheduler
    from data.zstack_dataset import ZStackSequenceDataset

    rl_cfg = config['rl']
    picl_cfg = config['picl']
    cur_cfg = rl_cfg['curriculum']
    mamba_cfg = rl_cfg['mamba']
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    ckpt_dir = Path(config['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 加载编码器
    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'],
        feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'],
        pretrained=False
    ).to(device)

    ckpt_path = ckpt_dir / 'picl_best.pth'
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
        print(f"加载预训练编码器: {ckpt_path}")
    else:
        print("警告: 未找到预训练编码器，使用随机初始化")

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # 加载数据
    merged_dir = 'data/merged'
    if not Path(merged_dir).exists():
        merged_dir = config['paths']['synthetic_dir']
        if not Path(merged_dir).exists():
            merged_dir = config['paths']['real_data_dir']

    dataset = ZStackSequenceDataset(merged_dir, patch_size=config['data']['patch_size'])
    print(f"加载 {len(dataset)} 个Z-stack样本")

    # 创建Agent
    agent = DQNAgent(
        obs_dim=picl_cfg['feature_dim'],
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

    # 课程调度
    scheduler = CurriculumScheduler(
        stage1_episodes=cur_cfg['stage1_episodes'],
        stage2_episodes=cur_cfg['stage2_episodes'],
        stage3_episodes=cur_cfg['stage3_episodes'],
        stage1_range=tuple(cur_cfg['stage1_range']),
        stage2_range=tuple(cur_cfg['stage2_range']),
        stage3_range=tuple(cur_cfg['stage3_range'])
    )

    # 训练
    total_episodes = max_episodes or rl_cfg['max_episodes']
    episode_rewards = []
    episode_errors = []
    best_avg_reward = -float('inf')

    print(f"\n开始RL训练, 共 {total_episodes} episodes...")
    print(f"动作空间: {rl_cfg['actions']} μm")

    for ep in range(total_episodes):
        t0 = time.time()
        init_range = scheduler.get_current_range(ep)

        sample_idx = np.random.randint(0, len(dataset))
        sample = dataset[sample_idx]

        env = AutoFocusEnv(
            z_stack_images=sample['images'].numpy(),
            z_positions=sample['z_positions'].numpy(),
            focus_index=sample['focus_index'],
            encoder=encoder,
            feature_dim=picl_cfg['feature_dim'],
            actions_um=rl_cfg['actions'],
            reward_weights=rl_cfg['reward'],
            focus_threshold=rl_cfg['reward']['focus_threshold'],
            max_steps=rl_cfg['max_steps_per_episode'],
            device=str(device),
            init_range=init_range
        )

        obs, info = env.reset()
        agent.begin_episode(obs)

        obs_history = [obs]
        action_history = []
        total_reward = 0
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
        final_error = info['error']
        update_info = agent.update()

        success = final_error < rl_cfg['reward']['focus_threshold']
        scheduler.report_result(success)

        episode_rewards.append(total_reward)
        episode_errors.append(final_error)

        # 打印
        if (ep + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_error = np.mean(episode_errors[-100:])
            sr = np.mean([e < rl_cfg['reward']['focus_threshold']
                          for e in episode_errors[-100:]])

            print(f"Episode {ep+1:5d}/{total_episodes} | "
                  f"Stage: {scheduler.get_stage_name():6s} | "
                  f"R: {avg_reward:7.2f} | "
                  f"Error: {avg_error:5.2f}μm | SR: {sr:.2%} | "
                  f"ε: {agent.get_epsilon():.3f}")

            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                agent.save(str(ckpt_dir / 'rl_best.pth'))

    agent.save(str(ckpt_dir / 'rl_final.pth'))
    print(f"\nRL训练完成！最优平均奖励: {best_avg_reward:.2f}")


def step6_evaluate(config):
    """步骤6: 评估与可视化"""
    print("\n" + "=" * 60)
    print("步骤 6: 评估与可视化")
    print("=" * 60)

    from visualize import visualize_otf_energy

    figure_dir = Path(config['paths']['figure_dir'])
    figure_dir.mkdir(parents=True, exist_ok=True)

    # OTF能量曲线
    print("生成OTF能量曲线...")
    visualize_otf_energy(config, figure_dir)

    # 检查是否有训练好的模型
    ckpt_dir = Path(config['paths']['checkpoint_dir'])

    if (ckpt_dir / 'picl_best.pth').exists():
        print("\n发现PI-CL模型，生成特征空间分析...")
        # 简单的特征提取测试
        from models.encoder import PICLEncoder
        device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

        encoder = PICLEncoder(
            backbone=config['picl']['backbone'],
            feature_dim=config['picl']['feature_dim'],
            proj_dims=config['picl']['proj_dims'],
            pretrained=False
        ).to(device)

        ckpt = torch.load(ckpt_dir / 'picl_best.pth', map_location=device,
                          weights_only=False)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
        encoder.eval()

        print(f"  编码器加载成功 (epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")

        # 用真实数据做特征提取测试
        real_dir = Path(config['paths']['real_data_dir'])
        if real_dir.exists():
            files = sorted(real_dir.glob("*.npz"))
            if files:
                _test_feature_extraction(encoder, files[0], config, device,
                                         figure_dir)

    if (ckpt_dir / 'rl_best.pth').exists():
        print("\n发现RL模型，可运行完整评估")
        print("运行: python evaluate.py --config config/real_data.yaml")
    else:
        print("\n未发现RL模型，跳过RL评估")

    print(f"\n所有可视化结果保存于: {figure_dir}")


def _test_feature_extraction(encoder, npz_path, config, device, figure_dir):
    """用真实数据测试特征提取 + 可视化"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = np.load(npz_path)
    images = data['images']
    z_positions = data['z_positions']
    focus_idx = int(data['focus_index'])

    print(f"  测试样本: {npz_path.name}, {len(images)}张图像")

    # 裁剪patch
    patch_size = config['data']['patch_size']
    _, H, W = images.shape
    top = max(0, (H - patch_size) // 2)
    left = max(0, (W - patch_size) // 2)

    features = []
    with torch.no_grad():
        for i in range(len(images)):
            patch = images[i, top:top+patch_size, left:left+patch_size]
            tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
            feat = encoder.extract_features(tensor).cpu().numpy().squeeze()
            features.append(feat)

    features = np.stack(features)

    # 计算到焦面特征的距离
    focus_feat = features[focus_idx]
    distances = np.linalg.norm(features - focus_feat, axis=1)

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(z_positions, distances, 'b-o', markersize=5, linewidth=2)
    ax.axvline(x=z_positions[focus_idx], color='red', linestyle='--',
               label=f'焦面 ({z_positions[focus_idx]:.1f}μm)')
    ax.set_xlabel('相对Z位置 (μm)', fontsize=12)
    ax.set_ylabel('到焦面的特征距离', fontsize=12)
    ax.set_title('PI-CL特征距离 vs Z位置（真实数据）', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = figure_dir / 'real_data_feature_distance.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  特征距离图已保存: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="真实数据端到端运行脚本")
    parser.add_argument("--step", type=str, default="all",
                        help="运行步骤: all / 1 / 1,2,3 / 4 等")
    parser.add_argument("--epochs", type=int, default=None,
                        help="PI-CL训练epoch数（覆盖配置）")
    parser.add_argument("--episodes", type=int, default=None,
                        help="RL训练episode数（覆盖配置）")
    parser.add_argument("--num-synthetic", type=int, default=None,
                        help="合成数据数量（覆盖配置）")
    args = parser.parse_args()

    config = load_config()

    if args.step == 'all':
        steps = [1, 2, 3, 4, 5, 6]
    else:
        steps = [int(s.strip()) for s in args.step.split(',')]

    print("=" * 60)
    print("PI-CL + Mamba RL 自动对焦系统 - 真实数据运行")
    print(f"运行步骤: {steps}")
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    t_start = time.time()

    if 1 in steps:
        step1_preprocess()

    if 2 in steps:
        step2_generate_synthetic(config, args.num_synthetic)

    if 3 in steps:
        step3_merge_data(config)

    if 4 in steps:
        step4_picl_train(config, args.epochs)

    if 5 in steps:
        step5_rl_train(config, args.episodes)

    if 6 in steps:
        step6_evaluate(config)

    total_time = time.time() - t_start
    print(f"\n总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")
    print("完成！")


if __name__ == "__main__":
    main()
