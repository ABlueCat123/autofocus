"""
合成Z-stack数据生成器：用PSF卷积模拟离焦图像序列
支持生成大规模合成训练数据用于PI-CL预训练
"""
import os
import numpy as np
from pathlib import Path
from typing import Optional
import yaml

from utils.optics import apply_psf_blur, generate_psf
from utils.metrics import find_dual_focus_planes


def generate_synthetic_sample(
    image_size: int = 512,
    z_range: tuple = (-50, 50),
    z_step: float = 0.5,
    wavelength: float = 0.55,
    NA: float = 0.75,
    n: float = 1.0,
    pixel_size: float = 0.1,
    noise_std: float = 0.02,
    rng: Optional[np.random.Generator] = None
) -> dict:
    """
    生成单个合成Z-stack样本

    流程:
        1. 生成合成清晰图像（混合几何结构+纹理模拟显微镜样本）
        2. 对每个z位置，用对应PSF卷积生成离焦图像
        3. 添加高斯噪声模拟传感器噪声

    参数:
        image_size: 图像尺寸（像素）
        z_range: Z轴范围 (min_z, max_z) μm
        z_step: Z轴步距 μm
        wavelength, NA, n, pixel_size: 光学参数
        noise_std: 高斯噪声标准差
        rng: 随机数生成器

    返回:
        dict: {
            'images': (N_z, H, W) float32数组，值域[0,1],
            'z_positions': (N_z,) z位置数组 (μm),
            'focus_index': 最佳焦面索引
        }
    """
    if rng is None:
        rng = np.random.default_rng()

    # ---------- 1. 生成合成清晰图像 ----------
    sharp_image = _generate_microscopy_like_image(image_size, rng)

    # ---------- 2. 生成Z-stack ----------
    z_positions = np.arange(z_range[0], z_range[1] + z_step / 2, z_step)
    n_z = len(z_positions)

    # 随机选择焦面位置（z=0不一定是焦面，增加多样性）
    focus_offset = rng.uniform(-5, 5)  # 焦面在±5μm范围内随机偏移
    z_relative = z_positions - focus_offset  # 相对于焦面的离焦量

    images = np.zeros((n_z, image_size, image_size), dtype=np.float32)
    focus_index = int(np.argmin(np.abs(z_relative)))

    for i, dz in enumerate(z_relative):
        # PSF卷积模拟离焦
        blurred = apply_psf_blur(sharp_image, dz, pixel_size, wavelength, NA, n)

        # 添加噪声
        noise = rng.normal(0, noise_std, blurred.shape).astype(np.float32)
        blurred = np.clip(blurred + noise, 0, 1)
        images[i] = blurred

    return {
        'images': images,
        'z_positions': z_positions.astype(np.float32),
        'focus_index': focus_index,
        'focus_z': float(z_positions[focus_index])
    }


def _generate_microscopy_like_image(size: int,
                                     rng: np.random.Generator) -> np.ndarray:
    """
    生成模拟显微镜样本的合成清晰图像
    包含：随机圆形（模拟细胞）、线条（模拟纤维）、纹理背景

    参数:
        size: 图像尺寸
        rng: 随机数生成器
    返回:
        image: (size, size) float32，值域[0,1]
    """
    image = np.ones((size, size), dtype=np.float32) * 0.1  # 暗背景

    # 添加随机纹理背景（Perlin噪声近似）
    for scale in [4, 8, 16, 32]:
        noise = rng.normal(0, 1, (size // scale, size // scale))
        # 双线性插值上采样
        from scipy.ndimage import zoom
        noise_up = zoom(noise, scale, order=1)
        # 确保尺寸匹配
        noise_up = noise_up[:size, :size]
        image += noise_up * (0.02 / scale)

    # 添加随机圆形（模拟细胞）
    n_circles = rng.integers(10, 30)
    for _ in range(n_circles):
        cx, cy = rng.integers(0, size, 2)
        radius = rng.integers(10, 50)
        brightness = rng.uniform(0.3, 0.9)

        y, x = np.ogrid[:size, :size]
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        # 高斯边缘的圆形
        circle = np.exp(-0.5 * (dist / radius) ** 2) * brightness
        image += circle

    # 添加随机线条（模拟纤维结构）
    n_lines = rng.integers(3, 10)
    for _ in range(n_lines):
        x0, y0 = rng.integers(0, size, 2)
        angle = rng.uniform(0, np.pi)
        length = rng.integers(50, 200)
        width = rng.uniform(1, 4)
        brightness = rng.uniform(0.2, 0.6)

        y, x = np.ogrid[:size, :size]
        # 线段参数化
        dx = np.cos(angle)
        dy = np.sin(angle)
        # 到线段的距离
        t = (x - x0) * dx + (y - y0) * dy
        t = np.clip(t, 0, length)
        px = x0 + t * dx
        py = y0 + t * dy
        dist = np.sqrt((x - px) ** 2 + (y - py) ** 2)
        line = np.exp(-0.5 * (dist / width) ** 2) * brightness
        image += line

    # 归一化到[0, 1]
    image = np.clip(image, 0, None)
    image = image / (image.max() + 1e-10)

    return image


def generate_dataset(
    output_dir: str,
    num_samples: int = 200,
    config_path: str = "config/default.yaml",
    seed: int = 42
):
    """
    批量生成合成Z-stack数据集并保存到磁盘

    参数:
        output_dir: 输出目录
        num_samples: 生成样本数量
        config_path: 配置文件路径
        seed: 随机种子
    """
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    optics_cfg = cfg['optics']
    data_cfg = cfg['data']

    rng = np.random.default_rng(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    z_range = tuple(optics_cfg['z_range'])
    z_step = optics_cfg['z_step']

    print(f"开始生成 {num_samples} 个合成Z-stack样本...")
    print(f"Z范围: {z_range} μm, 步距: {z_step} μm")
    print(f"图像尺寸: {data_cfg['image_size']}×{data_cfg['image_size']}")

    for i in range(num_samples):
        sample = generate_synthetic_sample(
            image_size=data_cfg['image_size'],
            z_range=z_range,
            z_step=z_step,
            wavelength=optics_cfg['wavelength'],
            NA=optics_cfg['NA'],
            n=optics_cfg['n'],
            pixel_size=optics_cfg['pixel_size'],
            rng=rng
        )

        # 保存为.npz文件
        save_path = output_path / f"sample_{i:04d}.npz"
        np.savez_compressed(
            save_path,
            images=sample['images'],
            z_positions=sample['z_positions'],
            focus_index=sample['focus_index'],
            focus_z=sample['focus_z']
        )

        if (i + 1) % 10 == 0:
            print(f"  已生成 {i + 1}/{num_samples}")

    print(f"数据集生成完成，保存于: {output_dir}")


# ============================================================
# 不平表面Z-stack生成（双层对焦扩展）
# ============================================================

def generate_height_map(size: int, num_bumps: int = 5,
                        max_height: float = 15.0,
                        rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    生成随机组织表面高度图

    模拟不平组织：多个高斯凸起叠加在基准面上
    高度图表示每个像素位置的组织表面高度偏移

    参数:
        size: 图像尺寸（像素）
        num_bumps: 凸起数量
        max_height: 最大高度起伏 (μm)
        rng: 随机数生成器
    返回:
        height_map: (size, size) 每个像素的表面高度偏移 (μm)，值域[0, max_height]
    """
    if rng is None:
        rng = np.random.default_rng()

    height_map = np.zeros((size, size), dtype=np.float32)
    y, x = np.ogrid[:size, :size]

    for _ in range(num_bumps):
        cx = rng.integers(size // 4, 3 * size // 4)
        cy = rng.integers(size // 4, 3 * size // 4)
        sigma = rng.uniform(size * 0.1, size * 0.3)
        amplitude = rng.uniform(0.3, 1.0) * max_height

        bump = amplitude * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
        height_map += bump

    # 归一化到 [0, max_height]
    if height_map.max() > 0:
        height_map = height_map / height_map.max() * max_height

    return height_map


def generate_uneven_surface_sample(
    image_size: int = 512,
    z_range: tuple = (-50, 50),
    z_step: float = 0.5,
    max_height: float = 15.0,
    num_bumps: int = 5,
    block_size: int = 64,
    wavelength: float = 0.55,
    NA: float = 0.75,
    n: float = 1.0,
    pixel_size: float = 0.1,
    noise_std: float = 0.02,
    rng: Optional[np.random.Generator] = None
) -> dict:
    """
    生成不平表面Z-stack样本

    与平坦版本的区别：每个空间块使用不同的离焦量（取决于局部高度）

    流程:
        1. 生成清晰图像和高度图 h(x,y)
        2. 对每个z位置，将图像分块，每块的局部离焦量 = z - h(block_center)
        3. 分块PSF卷积，边界平滑过渡

    参数:
        image_size: 图像尺寸
        z_range: Z轴范围 (μm)
        z_step: Z轴步距 (μm)
        max_height: 最大高度起伏 (μm)
        num_bumps: 凸起数量
        block_size: 分块大小（像素）
        wavelength, NA, n, pixel_size: 光学参数
        noise_std: 噪声标准差
        rng: 随机数生成器
    返回:
        dict包含images, z_positions, height_map, z_flat, z_top等
    """
    if rng is None:
        rng = np.random.default_rng()

    # 生成清晰图像和高度图
    sharp_image = _generate_microscopy_like_image(image_size, rng)
    height_map = generate_height_map(image_size, num_bumps, max_height, rng)

    z_positions = np.arange(z_range[0], z_range[1] + z_step / 2, z_step)
    n_z = len(z_positions)

    # 焦面偏移（基准面高度）
    base_z = rng.uniform(-5, 5)

    # 分块参数
    n_blocks = image_size // block_size
    # 预计算每个块中心的高度
    block_heights = np.zeros((n_blocks, n_blocks), dtype=np.float32)
    for bi in range(n_blocks):
        for bj in range(n_blocks):
            cy = bi * block_size + block_size // 2
            cx = bj * block_size + block_size // 2
            block_heights[bi, bj] = height_map[cy, cx]

    # 生成Z-stack
    images = np.zeros((n_z, image_size, image_size), dtype=np.float32)

    # 预计算每个block的高斯权重mask（用于平滑过渡）
    def _make_block_weight(bh, bw, sigma_ratio=0.4):
        """生成单个block的高斯权重，边缘衰减实现平滑过渡"""
        yy = np.linspace(-1, 1, bh)
        xx = np.linspace(-1, 1, bw)
        gy, gx = np.meshgrid(yy, xx, indexing='ij')
        w = np.exp(-(gx**2 + gy**2) / (2 * sigma_ratio**2))
        return w.astype(np.float32)

    for zi, z in enumerate(z_positions):
        # 分块卷积 + 高斯权重混合
        blurred = np.zeros_like(sharp_image)
        weight = np.zeros_like(sharp_image)

        for bi in range(n_blocks):
            for bj in range(n_blocks):
                y0 = bi * block_size
                x0 = bj * block_size
                y1 = min(y0 + block_size, image_size)
                x1 = min(x0 + block_size, image_size)

                # 扩展边界用于卷积（避免边缘伪影）
                pad = 16
                ey0 = max(0, y0 - pad)
                ex0 = max(0, x0 - pad)
                ey1 = min(image_size, y1 + pad)
                ex1 = min(image_size, x1 + pad)

                local_sharp = sharp_image[ey0:ey1, ex0:ex1]
                local_dz = z - base_z - block_heights[bi, bj]

                local_blurred = apply_psf_blur(
                    local_sharp, local_dz, pixel_size, wavelength, NA, n
                )

                # 裁剪回目标区域
                ry0 = y0 - ey0
                rx0 = x0 - ex0
                bh, bw = y1 - y0, x1 - x0
                block_result = local_blurred[ry0:ry0 + bh, rx0:rx0 + bw]

                # 高斯权重实现块间平滑过渡
                block_w = _make_block_weight(bh, bw)
                blurred[y0:y1, x0:x1] += block_result * block_w
                weight[y0:y1, x0:x1] += block_w

        blurred = blurred / np.maximum(weight, 1e-8)

        # 添加噪声
        noise = rng.normal(0, noise_std, blurred.shape).astype(np.float32)
        images[zi] = np.clip(blurred + noise, 0, 1)

    # 计算ground truth的Z_flat和Z_top
    result = find_dual_focus_planes(images, z_positions)

    return {
        'images': images,
        'z_positions': z_positions.astype(np.float32),
        'height_map': height_map,
        'z_flat': result['z_flat'],
        'z_top': result['z_top'],
        'focus_index_flat': result['focus_index_flat'],
        'focus_index_top': result['focus_index_top'],
        'ssv_curve': result['ssv_curve'],
        'global_sharpness': result['global_sharpness'],
        'is_flat': False
    }


def generate_mixed_dataset(
    output_dir: str,
    num_samples: int = 200,
    ratio_uneven: float = 0.5,
    config_path: str = "config/default.yaml",
    seed: int = 42
):
    """
    生成混合数据集（平坦 + 不平表面）

    参数:
        output_dir: 输出目录
        num_samples: 总样本数
        ratio_uneven: 不平表面样本比例
        config_path: 配置文件路径
        seed: 随机种子
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    optics_cfg = cfg['optics']
    data_cfg = cfg['data']
    dual_cfg = cfg.get('dual_focus', {}).get('synthetic', {})

    rng = np.random.default_rng(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    n_uneven = int(num_samples * ratio_uneven)
    n_flat = num_samples - n_uneven

    print(f"生成混合数据集: {n_flat}个平坦 + {n_uneven}个不平, 共{num_samples}个")

    idx = 0
    # 平坦样本
    for i in range(n_flat):
        sample = generate_synthetic_sample(
            image_size=data_cfg['image_size'],
            z_range=tuple(optics_cfg['z_range']),
            z_step=optics_cfg['z_step'],
            wavelength=optics_cfg['wavelength'],
            NA=optics_cfg['NA'],
            n=optics_cfg['n'],
            pixel_size=optics_cfg['pixel_size'],
            rng=rng
        )
        sample['is_flat'] = True
        np.savez_compressed(output_path / f"sample_{idx:04d}.npz", **sample)
        idx += 1
        if (idx) % 20 == 0:
            print(f"  已生成 {idx}/{num_samples}")

    # 不平表面样本
    bumps_range = dual_cfg.get('num_bumps_range', [3, 8])
    max_h = dual_cfg.get('max_height', 15.0)
    min_h = dual_cfg.get('min_height', 3.0)
    blk_size = dual_cfg.get('block_size', 64)

    for i in range(n_uneven):
        height = rng.uniform(min_h, max_h)
        n_bumps = rng.integers(bumps_range[0], bumps_range[1] + 1)

        sample = generate_uneven_surface_sample(
            image_size=data_cfg['image_size'],
            z_range=tuple(optics_cfg['z_range']),
            z_step=optics_cfg['z_step'],
            max_height=height,
            num_bumps=int(n_bumps),
            block_size=blk_size,
            wavelength=optics_cfg['wavelength'],
            NA=optics_cfg['NA'],
            n=optics_cfg['n'],
            pixel_size=optics_cfg['pixel_size'],
            rng=rng
        )
        np.savez_compressed(output_path / f"sample_{idx:04d}.npz", **sample)
        idx += 1
        if (idx) % 20 == 0:
            print(f"  已生成 {idx}/{num_samples}")

    print(f"混合数据集生成完成，保存于: {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="生成合成Z-stack数据集")
    parser.add_argument("--output", default="data/synthetic", help="输出目录")
    parser.add_argument("--num", type=int, default=200, help="样本数量")
    parser.add_argument("--config", default="config/default.yaml", help="配置路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--mode", choices=['flat', 'uneven', 'mixed'],
                        default='flat', help="生成模式")
    args = parser.parse_args()

    if args.mode == 'flat':
        generate_dataset(args.output, args.num, args.config, args.seed)
    elif args.mode == 'mixed':
        generate_mixed_dataset(args.output, args.num, config_path=args.config,
                               seed=args.seed)
    elif args.mode == 'uneven':
        generate_mixed_dataset(args.output, args.num, ratio_uneven=1.0,
                               config_path=args.config, seed=args.seed)
