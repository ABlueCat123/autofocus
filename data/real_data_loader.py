"""
真实Z-stack数据加载器
支持TIFF序列、PNG/JPG序列和多层TIFF文件
"""
import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, List


class RealZStackDataset(Dataset):
    """
    真实显微镜Z-stack数据集

    支持的数据组织格式:
        格式1 - 目录结构:
            data_dir/
              sample_001/
                z_-50.0.tiff
                z_-49.5.tiff
                ...
              sample_002/
                ...

        格式2 - 多层TIFF:
            data_dir/
              sample_001.tiff  (多页TIFF，每页对应一个z层)
              z_positions.txt  (z位置列表)

        格式3 - PNG/JPG序列:
            data_dir/
              sample_001/
                frame_000.png
                frame_001.png
                ...
              z_positions.txt  (z位置列表)
    """

    def __init__(
        self,
        data_dir: str,
        patch_size: int = 224,
        z_positions: Optional[np.ndarray] = None,
        z_range: tuple = (-50, 50),
        z_step: float = 0.5,
        transform=None,
        seed: int = 42
    ):
        """
        参数:
            data_dir: 数据目录
            patch_size: 裁剪patch尺寸
            z_positions: 手动指定z位置；None则从文件名/配置推断
            z_range: z范围 (μm)，仅在无z位置信息时使用
            z_step: z步距 (μm)
            transform: 数据增强
            seed: 随机种子
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.transform = transform
        self.rng = np.random.default_rng(seed)

        if not self.data_dir.exists():
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        # 自动检测数据格式并加载
        self.samples = self._scan_data(z_positions, z_range, z_step)

        if len(self.samples) == 0:
            raise FileNotFoundError(f"在 {data_dir} 中未找到有效数据")

        print(f"加载了 {len(self.samples)} 个Z-stack样本")

    def _scan_data(self, z_positions, z_range, z_step) -> list:
        """扫描数据目录，自动检测格式"""
        samples = []

        # 尝试查找子目录（格式1/3）
        subdirs = [d for d in self.data_dir.iterdir() if d.is_dir()]

        if subdirs:
            for subdir in sorted(subdirs):
                sample = self._load_image_sequence(subdir, z_positions,
                                                   z_range, z_step)
                if sample is not None:
                    samples.append(sample)
        else:
            # 尝试查找多层TIFF（格式2）
            tiff_files = list(self.data_dir.glob("*.tiff")) + \
                         list(self.data_dir.glob("*.tif"))
            for tf in sorted(tiff_files):
                sample = self._load_multi_tiff(tf, z_positions,
                                               z_range, z_step)
                if sample is not None:
                    samples.append(sample)

        return samples

    def _load_image_sequence(self, directory: Path,
                             z_positions, z_range, z_step) -> Optional[dict]:
        """从图像序列目录加载Z-stack"""
        # 查找图像文件
        exts = ['*.tiff', '*.tif', '*.png', '*.jpg', '*.jpeg']
        image_files = []
        for ext in exts:
            image_files.extend(directory.glob(ext))
        image_files = sorted(image_files)

        if len(image_files) == 0:
            return None

        # 尝试从文件名提取z位置
        z_values = []
        for f in image_files:
            match = re.search(r'z[_=]?([-+]?\d*\.?\d+)', f.stem, re.IGNORECASE)
            if match:
                z_values.append(float(match.group(1)))

        # 加载图像
        images = []
        for f in image_files:
            img = self._load_image(f)
            if img is not None:
                images.append(img)

        if len(images) == 0:
            return None

        images = np.stack(images, axis=0)  # (N_z, H, W)

        # 确定z位置
        if len(z_values) == len(images):
            z_pos = np.array(z_values, dtype=np.float32)
        elif z_positions is not None and len(z_positions) == len(images):
            z_pos = np.array(z_positions, dtype=np.float32)
        else:
            # 生成均匀z位置
            z_pos = np.linspace(z_range[0], z_range[1],
                                len(images), dtype=np.float32)

        # 估计焦面（使用Brenner梯度）
        from utils.metrics import brenner_gradient
        scores = [brenner_gradient(img) for img in images]
        focus_index = int(np.argmax(scores))

        return {
            'images': images.astype(np.float32),
            'z_positions': z_pos,
            'focus_index': focus_index
        }

    def _load_multi_tiff(self, tiff_path: Path,
                         z_positions, z_range, z_step) -> Optional[dict]:
        """加载多层TIFF文件"""
        try:
            from PIL import Image
            img = Image.open(tiff_path)

            images = []
            for i in range(img.n_frames):
                img.seek(i)
                frame = np.array(img, dtype=np.float32)
                if frame.ndim == 3:
                    frame = frame.mean(axis=-1)
                # 归一化到[0,1]
                fmax = frame.max()
                if fmax > 0:
                    frame = frame / fmax
                images.append(frame)

            images = np.stack(images, axis=0)

            # z位置
            if z_positions is not None and len(z_positions) == len(images):
                z_pos = np.array(z_positions, dtype=np.float32)
            else:
                # 查找同名的z位置文件
                z_file = tiff_path.with_suffix('.txt')
                if z_file.exists():
                    z_pos = np.loadtxt(z_file, dtype=np.float32)
                else:
                    z_pos = np.linspace(z_range[0], z_range[1],
                                        len(images), dtype=np.float32)

            from utils.metrics import brenner_gradient
            scores = [brenner_gradient(img) for img in images]
            focus_index = int(np.argmax(scores))

            return {
                'images': images,
                'z_positions': z_pos,
                'focus_index': focus_index
            }
        except Exception as e:
            print(f"无法加载 {tiff_path}: {e}")
            return None

    def _load_image(self, path: Path) -> Optional[np.ndarray]:
        """加载单张图像并归一化"""
        try:
            from PIL import Image
            img = Image.open(path)
            arr = np.array(img, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.mean(axis=-1)  # 转灰度
            # 归一化到[0,1]
            amax = arr.max()
            if amax > 0:
                arr = arr / amax
            return arr
        except Exception as e:
            print(f"无法加载图像 {path}: {e}")
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回一个完整Z-stack的随机patch序列

        返回:
            dict: {
                'images': (N_z, 1, patch_H, patch_W) tensor,
                'z_positions': (N_z,) tensor,
                'focus_index': int
            }
        """
        sample = self.samples[idx]
        images = sample['images']     # (N_z, H, W)
        z_pos = sample['z_positions']
        focus_idx = sample['focus_index']

        _, H, W = images.shape

        # 随机裁剪patch
        top = self.rng.integers(0, max(1, H - self.patch_size))
        left = self.rng.integers(0, max(1, W - self.patch_size))
        patches = images[:, top:top + self.patch_size,
                         left:left + self.patch_size]

        # 转tensor
        patches_t = torch.from_numpy(patches).unsqueeze(1).float()  # (N_z, 1, H, W)
        z_pos_t = torch.from_numpy(z_pos).float()

        if self.transform:
            patches_t = self.transform(patches_t)

        return {
            'images': patches_t,
            'z_positions': z_pos_t,
            'focus_index': focus_idx
        }
