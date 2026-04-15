"""
真实显微镜Z-stack数据预处理脚本
将 mc/mc2/mc3/mc4/mc5 文件夹中的PNG图像转换为项目所需的 .npz 格式

数据格式:
    mc/mc_idx0_z-5315.709961.png  →  idx=0, z=-5315.709961
    mc/mc_idx1_z-5325.709961.png  →  idx=1, z=-5325.709961
    ...

处理流程:
    1. 按idx排序加载所有PNG图像
    2. 从文件名提取Z位置
    3. 将Z位置做相对化处理（以焦面为零点）
    4. 转灰度、归一化到[0,1]
    5. 用Brenner梯度估计最佳焦面
    6. 保存为 sample_XXXX.npz
    7. 生成诊断图
"""

import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

# 添加项目根目录到path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.metrics import (brenner_gradient, laplacian_variance,
                            sharpness_spatial_variance, find_dual_focus_planes)


def parse_filename(filename: str) -> dict:
    """
    从文件名解析 idx 和 z 位置
    格式: scan_000000_x12558.5_y-6953.3_z-6847.8.png
    """
    stem = Path(filename).stem

    # 提取 scan 编号作为 idx
    idx_match = re.search(r'scan_(\d+)', stem)
    if idx_match is None:
        return None
    idx = int(idx_match.group(1))

    # 提取 z 位置 (支持负数和小数)
    z_match = re.search(r'z(-?\d+\.?\d*)', stem)
    if z_match is None:
        return None
    z = float(z_match.group(1))

    return {'idx': idx, 'z': z, 'filename': filename}


def load_zstack_from_folder(folder_path: str) -> dict:
    """
    从文件夹加载一组Z-stack图像

    参数:
        folder_path: 包含PNG图像的文件夹路径

    返回:
        dict: {
            'images': (N_z, H, W) float32 数组,
            'z_positions': (N_z,) float32 数组,
            'folder_name': str
        }
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"  跳过: 文件夹不存在 {folder}")
        return None

    # 查找所有 PNG 文件
    png_files = list(folder.glob("*.png"))
    if len(png_files) == 0:
        print(f"  跳过: {folder} 中无PNG文件")
        return None

    # 解析文件名
    entries = []
    for f in png_files:
        parsed = parse_filename(f.name)
        if parsed is not None:
            parsed['path'] = f
            entries.append(parsed)

    if len(entries) == 0:
        print(f"  跳过: {folder} 中无法解析文件名")
        return None

    # 按idx排序
    entries.sort(key=lambda e: e['idx'])

    # 加载图像
    images = []
    z_positions = []
    for e in entries:
        img = Image.open(e['path'])
        arr = np.array(img, dtype=np.float32)
        # 转灰度
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        # 归一化到[0,1]
        amax = arr.max()
        if amax > 0:
            arr = arr / amax
        images.append(arr)
        z_positions.append(e['z'])

    images = np.stack(images, axis=0)  # (N_z, H, W)
    z_positions = np.array(z_positions, dtype=np.float32)

    print(f"  {folder.name}: 加载了 {len(images)} 张图像, "
          f"尺寸 {images.shape[1]}x{images.shape[2]}, "
          f"Z范围 [{z_positions.min():.1f}, {z_positions.max():.1f}]")

    return {
        'images': images,
        'z_positions': z_positions,
        'folder_name': folder.name
    }


def process_zstack(data: dict, relative_z: bool = True) -> dict:
    """
    处理Z-stack数据：估计焦面、计算清晰度指标

    参数:
        data: load_zstack_from_folder 返回的数据
        relative_z: 是否将Z位置做相对化处理

    返回:
        处理后的数据字典（可直接保存为npz）
    """
    images = data['images']
    z_pos = data['z_positions'].copy()
    folder_name = data['folder_name']

    # 计算清晰度指标
    brenner_scores = np.array([brenner_gradient(img) for img in images])
    
    # 焦面 = 清晰度最高的Z位置
    focus_index = int(np.argmax(brenner_scores))
    focus_z_absolute = float(z_pos[focus_index])

    # 相对化Z位置（以焦面为零点）
    if relative_z:
        z_pos = z_pos - focus_z_absolute

    # 计算SSV
    ssv_scores = np.array([sharpness_spatial_variance(img) for img in images])

    print(f"    焦面: idx={focus_index}, Z={focus_z_absolute:.2f} (绝对值)")
    print(f"    Brenner最大值: {brenner_scores.max():.4f}, "
          f"Brenner最小值: {brenner_scores.min():.4f}")
    print(f"    SSV最大值: {ssv_scores.max():.6f}")

    return {
        'images': images,
        'z_positions': z_pos,
        'focus_index': focus_index,
        'focus_z': float(z_pos[focus_index]),
        'brenner_scores': brenner_scores,
        'ssv_scores': ssv_scores,
        'folder_name': folder_name,
        'focus_z_absolute': focus_z_absolute
    }


def save_as_npz(processed_data: dict, output_path: str):
    """保存为项目兼容的 .npz 格式"""
    np.savez_compressed(
        output_path,
        images=processed_data['images'],
        z_positions=processed_data['z_positions'],
        focus_index=processed_data['focus_index'],
        focus_z=processed_data['focus_z'],
        is_flat=True  # 真实数据暂标记为平坦
    )


def plot_diagnostics(all_processed: list, output_dir: str):
    """
    绘制诊断图：清晰度曲线 + SSV曲线 + 样本图像

    参数:
        all_processed: 所有处理后的数据列表
        output_dir: 输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    n = len(all_processed)

    # ===== 图1: 清晰度曲线 =====
    fig, axes = plt.subplots(n, 2, figsize=(16, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, data in enumerate(all_processed):
        z_pos = data['z_positions']
        brenner = data['brenner_scores']
        ssv = data['ssv_scores']
        focus_idx = data['focus_index']
        name = data['folder_name']

        # 归一化
        brenner_norm = brenner / (brenner.max() + 1e-10)

        # 清晰度曲线
        axes[i, 0].plot(z_pos, brenner_norm, 'b-o', markersize=4, linewidth=1.5,
                        label='Brenner梯度')
        axes[i, 0].axvline(x=z_pos[focus_idx], color='red', linestyle='--',
                           alpha=0.8, label=f'焦面 Z={z_pos[focus_idx]:.1f}')
        axes[i, 0].set_ylabel('归一化清晰度')
        axes[i, 0].set_title(f'{name} - 清晰度曲线')
        axes[i, 0].legend(fontsize=8)
        axes[i, 0].grid(True, alpha=0.3)

        # SSV曲线
        axes[i, 1].plot(z_pos, ssv, 'g-o', markersize=4, linewidth=1.5,
                        label='SSV')
        axes[i, 1].axvline(x=z_pos[focus_idx], color='red', linestyle='--',
                           alpha=0.5, label=f'焦面')
        axes[i, 1].set_ylabel('SSV')
        axes[i, 1].set_title(f'{name} - 清晰度空间方差')
        axes[i, 1].legend(fontsize=8)
        axes[i, 1].grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel('相对Z位置 (μm)')
    axes[-1, 1].set_xlabel('相对Z位置 (μm)')

    plt.tight_layout()
    save_path = output_path / 'real_data_diagnostics.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n诊断图已保存: {save_path}")

    # ===== 图2: 每组Z-stack的焦面附近图像对比 =====
    fig, axes = plt.subplots(n, 5, figsize=(20, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, data in enumerate(all_processed):
        images = data['images']
        z_pos = data['z_positions']
        focus_idx = data['focus_index']
        name = data['folder_name']
        n_z = len(images)

        # 选5个代表性位置
        indices = [0, max(0, focus_idx - 3), focus_idx,
                   min(n_z - 1, focus_idx + 3), n_z - 1]
        indices = sorted(set(indices))
        # 如果少于5个，在中间补充
        while len(indices) < 5 and len(indices) < n_z:
            for j in range(1, n_z):
                if focus_idx + j < n_z and (focus_idx + j) not in indices:
                    indices.append(focus_idx + j)
                    break
                if focus_idx - j >= 0 and (focus_idx - j) not in indices:
                    indices.append(focus_idx - j)
                    break
            else:
                break
            indices = sorted(set(indices))
        indices = indices[:5]

        for j, idx in enumerate(indices):
            axes[i, j].imshow(images[idx], cmap='gray', vmin=0, vmax=1)
            title = f'Z={z_pos[idx]:.1f}'
            if idx == focus_idx:
                title += ' ★焦面'
                axes[i, j].set_title(title, fontsize=9, color='red',
                                     fontweight='bold')
            else:
                axes[i, j].set_title(title, fontsize=9)
            axes[i, j].axis('off')
        axes[i, 0].set_ylabel(name, fontsize=11, rotation=0, labelpad=50)

    plt.suptitle('真实Z-Stack图像样本（★标记为估计焦面）', fontsize=14)
    plt.tight_layout()
    save_path = output_path / 'real_data_samples.png'
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"样本图已保存: {save_path}")


def main():
    """主函数：预处理所有真实数据"""
    # 配置路径
    base_dir = Path(__file__).parent.parent / 'data'  # 科研/data 目录
    data_folders = [f'mc{i}' for i in range(300)]  # mc0~mc299
    output_dir = Path(__file__).parent / 'data' / 'real'
    figure_dir = Path(__file__).parent / 'figures'

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("真实显微镜Z-Stack数据预处理")
    print("=" * 60)

    all_processed = []
    sample_idx = 0

    for folder_name in data_folders:
        folder_path = base_dir / folder_name
        print(f"\n处理 {folder_name}...")

        # 加载
        raw_data = load_zstack_from_folder(str(folder_path))
        if raw_data is None:
            continue

        # 处理
        processed = process_zstack(raw_data, relative_z=True)
        all_processed.append(processed)

        # 保存
        save_path = output_dir / f'sample_{sample_idx:04d}.npz'
        save_as_npz(processed, str(save_path))
        print(f"    已保存: {save_path}")
        sample_idx += 1

    print(f"\n共处理 {len(all_processed)} 组Z-stack数据")
    print(f"数据保存目录: {output_dir}")

    # 诊断图
    if len(all_processed) > 0:
        print("\n生成诊断图...")
        plot_diagnostics(all_processed, str(figure_dir))

    # 打印数据统计
    print("\n" + "=" * 60)
    print("数据统计")
    print("=" * 60)
    for data in all_processed:
        z_pos = data['z_positions']
        z_step = abs(z_pos[1] - z_pos[0]) if len(z_pos) > 1 else 0
        print(f"  {data['folder_name']:6s}: "
              f"Z范围=[{z_pos.min():.1f}, {z_pos.max():.1f}], "
              f"步距={z_step:.1f}μm, "
              f"焦面idx={data['focus_index']}, "
              f"图像数={len(data['images'])}")

    return all_processed


if __name__ == "__main__":
    main()
