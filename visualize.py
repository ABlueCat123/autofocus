"""
可视化脚本：t-SNE特征空间、对焦轨迹、训练曲线等
"""
import os
import yaml
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pathlib import Path
from sklearn.manifold import TSNE

from models.encoder import PICLEncoder
from data.zstack_dataset import ZStackSequenceDataset


# 设置中文字体（避免方框）
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False


def visualize_tsne(encoder, dataset, config, device, output_dir,
                   num_samples=2000, perplexity=30):
    """
    t-SNE可视化PI-CL特征空间

    验证目标:
        1. 相近z位置的特征应聚在一起
        2. 焦面(z≈0)附近的特征应有明显簇
        3. 特征距离应与离焦量呈单调关系
    """
    print("提取特征用于t-SNE可视化...")
    features_list = []
    z_positions_list = []

    encoder.eval()
    with torch.no_grad():
        count = 0
        for i in range(min(len(dataset), 20)):  # 最多用20个Z-stack
            sample = dataset[i]
            images = sample['images'].to(device)  # (N_z, 1, H, W)
            z_pos = sample['z_positions'].numpy()

            # 分batch提取特征
            batch_size = 32
            for start in range(0, len(images), batch_size):
                end = min(start + batch_size, len(images))
                batch = images[start:end]
                feats = encoder.extract_features(batch)
                features_list.append(feats.cpu().numpy())
                z_positions_list.extend(z_pos[start:end])
                count += end - start

            if count >= num_samples:
                break

    features = np.concatenate(features_list, axis=0)[:num_samples]
    z_values = np.array(z_positions_list)[:num_samples]

    print(f"提取了 {len(features)} 个特征，开始t-SNE降维...")

    # t-SNE降维
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                n_iter=1000)
    embeddings = tsne.fit_transform(features)

    # ---------- 绘图1: 按z位置着色 ----------
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    sc = axes[0].scatter(embeddings[:, 0], embeddings[:, 1],
                         c=z_values, cmap='coolwarm', s=8, alpha=0.6)
    axes[0].set_title('t-SNE特征空间（按Z位置着色）')
    axes[0].set_xlabel('t-SNE维度1')
    axes[0].set_ylabel('t-SNE维度2')
    plt.colorbar(sc, ax=axes[0], label='Z位置 (μm)')

    # ---------- 绘图2: 按离焦量着色 ----------
    dz_values = np.abs(z_values)
    sc2 = axes[1].scatter(embeddings[:, 0], embeddings[:, 1],
                          c=dz_values, cmap='viridis', s=8, alpha=0.6)
    axes[1].set_title('t-SNE特征空间（按离焦量着色）')
    axes[1].set_xlabel('t-SNE维度1')
    axes[1].set_ylabel('t-SNE维度2')
    plt.colorbar(sc2, ax=axes[1], label='|Δz| (μm)')

    plt.tight_layout()
    save_path = output_dir / 'tsne_feature_space.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"t-SNE可视化已保存: {save_path}")

    # ---------- 绘图3: 特征距离 vs 离焦量 ----------
    fig, ax = plt.subplots(figsize=(8, 6))

    # 计算各z位置特征到焦面特征的距离
    # 找到最接近z=0的特征作为参考
    focus_idx = np.argmin(np.abs(z_values))
    focus_feat = features[focus_idx]
    distances = np.linalg.norm(features - focus_feat, axis=1)

    ax.scatter(z_values, distances, s=5, alpha=0.3, c='steelblue')
    ax.set_xlabel('Z位置 (μm)')
    ax.set_ylabel('到焦面的特征距离')
    ax.set_title('特征距离 vs Z位置（验证单调性）')
    ax.grid(True, alpha=0.3)

    save_path = output_dir / 'feature_distance_vs_z.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"特征距离图已保存: {save_path}")


def visualize_focus_trajectories(eval_results_path, config, output_dir,
                                 num_trajectories=10):
    """
    可视化对焦轨迹

    绘制RL agent的Z轴位置随步数的变化
    """
    data = np.load(eval_results_path, allow_pickle=True)

    if 'final_errors' not in data:
        print("评估结果中无轨迹数据，跳过轨迹可视化")
        return

    final_errors = data['final_errors']
    step_counts = data['step_counts']

    # ---------- 绘图1: 误差分布 ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].hist(final_errors, bins=50, color='steelblue', alpha=0.7,
                 edgecolor='black')
    axes[0].axvline(x=config['eval']['success_threshold'], color='red',
                    linestyle='--', label=f'成功阈值 ({config["eval"]["success_threshold"]}μm)')
    axes[0].set_xlabel('最终对焦误差 (μm)')
    axes[0].set_ylabel('频次')
    axes[0].set_title('对焦误差分布')
    axes[0].legend()

    # ---------- 绘图2: 步数分布 ----------
    axes[1].hist(step_counts, bins=30, color='coral', alpha=0.7,
                 edgecolor='black')
    axes[1].set_xlabel('对焦步数')
    axes[1].set_ylabel('频次')
    axes[1].set_title('对焦步数分布')

    # ---------- 绘图3: CSR曲线 ----------
    if 'csr' in data:
        csr = data['csr']
        axes[2].plot(range(len(csr)), csr, 'b-', linewidth=2)
        axes[2].set_xlabel('步数')
        axes[2].set_ylabel('累积成功率')
        axes[2].set_title('累积成功率曲线 CSR(k)')
        axes[2].set_ylim([0, 1.05])
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / 'evaluation_results.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"评估结果可视化已保存: {save_path}")


def visualize_otf_energy(config, output_dir):
    """可视化OTF能量曲线"""
    from utils.optics import z_to_otf_energy_curve

    optics = config['optics']
    z_range = optics['z_range']
    z_positions = np.linspace(z_range[0], z_range[1], 500)
    energies = z_to_otf_energy_curve(z_positions, optics['wavelength'],
                                     optics['NA'], optics['n'])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z_positions, energies, 'b-', linewidth=2)
    ax.set_xlabel('Z位置 (μm)')
    ax.set_ylabel('OTF能量')
    ax.set_title(f'OTF能量曲线 (λ={optics["wavelength"]}μm, NA={optics["NA"]})')
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='焦面')
    ax.legend()

    save_path = output_dir / 'otf_energy_curve.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"OTF能量曲线已保存: {save_path}")


def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    output_dir = Path(config['paths']['figure_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ['tsne', 'all']:
        # 加载编码器
        encoder = PICLEncoder(
            backbone=config['picl']['backbone'],
            feature_dim=config['picl']['feature_dim'],
            proj_dims=config['picl']['proj_dims'],
            pretrained=False
        ).to(device)

        ckpt_path = Path(config['paths']['checkpoint_dir']) / 'picl_best.pth'
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device)
            encoder.load_state_dict(ckpt['encoder_state_dict'])
            print(f"加载编码器: {ckpt_path}")
        else:
            print("未找到预训练编码器，使用随机初始化（仅供测试）")

        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False

        dataset = ZStackSequenceDataset(
            config['paths']['synthetic_dir'],
            patch_size=config['data']['patch_size']
        )

        visualize_tsne(encoder, dataset, config, device, output_dir)

    if args.mode in ['trajectory', 'all']:
        eval_path = output_dir / 'eval_results.npz'
        if eval_path.exists():
            visualize_focus_trajectories(eval_path, config, output_dir)
        else:
            print(f"未找到评估结果 {eval_path}，请先运行 evaluate.py")

    if args.mode in ['otf', 'all']:
        visualize_otf_energy(config, output_dir)

    if args.mode in ['ssv_curve', 'all']:
        visualize_ssv_curves(config, output_dir)

    print(f"\n所有可视化结果保存于: {output_dir}")


def visualize_ssv_curves(config, output_dir, num_samples=6):
    """
    可视化SSV曲线：展示全局清晰度和SSV随Z位置的变化
    验证Z_flat(全局峰值)和Z_top(SSV峰值)的可区分性
    """
    from utils.metrics import find_dual_focus_planes

    data_dir = Path(config['paths']['synthetic_dir'])
    files = sorted(data_dir.glob("*.npz"))

    if not files:
        print(f"未找到数据: {data_dir}")
        return

    # 优先选择不平表面样本
    uneven_files = []
    flat_files = []
    for f in files:
        data = np.load(f, allow_pickle=True)
        if not data.get('is_flat', True):
            uneven_files.append(f)
        else:
            flat_files.append(f)

    selected = uneven_files[:num_samples // 2] + flat_files[:num_samples // 2]
    if len(selected) < num_samples:
        selected = files[:num_samples]

    n = len(selected)
    fig, axes = plt.subplots(n, 2, figsize=(14, 3.5 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, f in enumerate(selected):
        data = np.load(f, allow_pickle=True)
        images = data['images']
        z_positions = data['z_positions']
        is_flat = data.get('is_flat', True)

        if images.ndim == 4:
            images = images[:, 0, :, :]

        result = find_dual_focus_planes(images, z_positions)

        # 全局清晰度曲线
        gs = result['global_sharpness']
        gs_norm = gs / (gs.max() + 1e-10)
        axes[i, 0].plot(z_positions, gs_norm, 'b-', linewidth=1.5)
        axes[i, 0].axvline(x=result['z_flat'], color='r', linestyle='--',
                           alpha=0.8, label=f'Z_flat={result["z_flat"]:.1f}μm')
        axes[i, 0].set_ylabel('归一化清晰度')
        axes[i, 0].set_title(f'样本 {f.stem} ({"平坦" if is_flat else "不平"})')
        axes[i, 0].legend(fontsize=8)
        axes[i, 0].grid(True, alpha=0.3)

        # SSV曲线
        ssv = result['ssv_curve']
        axes[i, 1].plot(z_positions, ssv, 'g-', linewidth=1.5)
        axes[i, 1].axvline(x=result['z_top'], color='orange', linestyle='--',
                           alpha=0.8, label=f'Z_top={result["z_top"]:.1f}μm')
        axes[i, 1].axvline(x=result['z_flat'], color='r', linestyle=':',
                           alpha=0.5, label=f'Z_flat={result["z_flat"]:.1f}μm')
        axes[i, 1].set_ylabel('SSV')
        axes[i, 1].set_title(f'ΔZ={result["height_range"]:.1f}μm, '
                              f'{"平坦" if result["is_flat"] else "不平"}')
        axes[i, 1].legend(fontsize=8)
        axes[i, 1].grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel('Z位置 (μm)')
    axes[-1, 1].set_xlabel('Z位置 (μm)')

    plt.tight_layout()
    save_path = output_dir / 'ssv_curves.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"SSV曲线可视化已保存: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化工具")
    parser.add_argument("--mode",
                        choices=['tsne', 'trajectory', 'otf', 'ssv_curve', 'all'],
                        default='all', help="可视化模式")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    main(args)
