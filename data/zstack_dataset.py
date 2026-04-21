"""
Z-stack数据集：用于PI-CL预训练的对比学习数据加载器
支持正/负样本对采样、随机Patch裁剪、数据增强
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Tuple
import yaml


class ZStackDataset(Dataset):
    """
    PI-CL对比学习数据集

    每次__getitem__返回一个样本三元组:
        - anchor: 锚点图像patch
        - positive: 正样本patch（与anchor的Δz < delta_z_pos）
        - negative: 负样本patch（与anchor的Δz > delta_z_neg_min）
        - z_anchor, z_pos, z_neg: 对应的z位置
        - dz_pos, dz_neg: 对应的Δz
    """

    def __init__(
        self,
        data_dir: str,
        patch_size: int = 224,
        patches_per_image: int = 4,
        delta_z_pos: float = 2.0,
        delta_z_neg_min: float = 5.0,
        transform=None,
        split: str = 'train',
        train_ratio: float = 0.8,
        seed: int = 42
    ):
        """
        参数:
            data_dir: 数据目录（包含.npz文件）
            patch_size: 裁剪patch尺寸
            patches_per_image: 每张图像采样patch数
            delta_z_pos: 正样本对最大Δz (μm)
            delta_z_neg_min: 负样本对最小Δz (μm)
            transform: 数据增强变换
            split: 'train' 或 'val'
            train_ratio: 训练集比例
            seed: 随机种子
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.delta_z_pos = delta_z_pos
        self.delta_z_neg_min = delta_z_neg_min
        self.transform = transform

        # 查找所有npz文件
        all_files = sorted(self.data_dir.glob("*.npz"))
        if len(all_files) == 0:
            raise FileNotFoundError(f"数据目录 {data_dir} 中未找到.npz文件")

        # 划分训练/验证集
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(all_files))
        n_train = int(len(all_files) * train_ratio)

        if split == 'train':
            self.files = [all_files[i] for i in indices[:n_train]]
        else:
            self.files = [all_files[i] for i in indices[n_train:]]

        # 预加载z_positions信息用于快速采样
        self._preload_metadata()

        self.rng = np.random.default_rng(seed + (0 if split == 'train' else 1))

    def _preload_metadata(self):
        """预加载每个样本的元数据和图像到内存（避免反复磁盘IO）"""
        self.metadata = []
        total_bytes = 0
        for i, f in enumerate(self.files):
            try:
                data = np.load(f)
                images = data['images']       # (N_z, H, W)
                z_positions = data['z_positions']
                self.metadata.append({
                    'images': images,
                    'z_positions': z_positions,
                    'focus_index': int(data['focus_index']),
                    'n_z': len(z_positions),
                    'path': f
                })
                total_bytes += images.nbytes
                if (i + 1) % 20 == 0:
                    print(f"  预加载: {i+1}/{len(self.files)} ({total_bytes/1e9:.1f} GB)")
            except Exception as e:
                print(f"警告: 跳过损坏文件 {f.name}: {e}")
                continue
        print(f"  预加载完成: {len(self.metadata)} 个文件, {total_bytes/1e9:.2f} GB 内存")

    def __len__(self):
        """数据集大小：返回有效样本数（每个Z-stack文件计为一个样本单位）"""
        return max(1, len(self.metadata))

    def __getitem__(self, idx):
        """
        采样一个(anchor, positive, negative)三元组

        返回:
            dict: {
                'anchor': (1, H, W) tensor,
                'positive': (1, H, W) tensor,
                'negative': (1, H, W) tensor,
                'z_anchor': float, 'z_pos': float, 'z_neg': float,
                'dz_pos': float, 'dz_neg': float,
                'focus_z': float  # 焦面z位置
            }
        """
        # 随机选择一个Z-stack文件
        file_idx = self.rng.integers(0, len(self.metadata))
        meta = self.metadata[file_idx]
        images = meta['images']            # (N_z, H, W) 已在内存中
        z_positions = meta['z_positions']
        focus_idx = meta['focus_index']

        n_z, H, W = images.shape
        z_step = abs(z_positions[1] - z_positions[0]) if n_z > 1 else 0.5

        # ---------- 采样anchor ----------
        anchor_idx = self.rng.integers(0, n_z)
        z_anchor = z_positions[anchor_idx]

        # ---------- 采样positive（Δz < delta_z_pos）----------
        max_offset = max(1, int(self.delta_z_pos / z_step))
        pos_candidates = list(range(
            max(0, anchor_idx - max_offset),
            min(n_z, anchor_idx + max_offset + 1)
        ))
        # 排除自身
        if anchor_idx in pos_candidates and len(pos_candidates) > 1:
            pos_candidates.remove(anchor_idx)
        pos_idx = self.rng.choice(pos_candidates)
        z_pos = z_positions[pos_idx]

        # ---------- 采样negative（Δz > delta_z_neg_min）----------
        min_offset = max(1, int(self.delta_z_neg_min / z_step))
        neg_candidates = (
            list(range(0, max(0, anchor_idx - min_offset))) +
            list(range(min(n_z, anchor_idx + min_offset + 1), n_z))
        )
        if len(neg_candidates) == 0:
            # 如果没有足够远的样本，选择最远的
            neg_idx = 0 if anchor_idx > n_z // 2 else n_z - 1
        else:
            neg_idx = self.rng.choice(neg_candidates)
        z_neg = z_positions[neg_idx]

        # ---------- 随机裁剪patch ----------
        top = self.rng.integers(0, max(1, H - self.patch_size))
        left = self.rng.integers(0, max(1, W - self.patch_size))

        anchor_patch = images[anchor_idx, top:top + self.patch_size,
                              left:left + self.patch_size]
        pos_patch = images[pos_idx, top:top + self.patch_size,
                           left:left + self.patch_size]
        neg_patch = images[neg_idx, top:top + self.patch_size,
                           left:left + self.patch_size]

        # 转为tensor (1, H, W)
        anchor_t = torch.from_numpy(anchor_patch).unsqueeze(0).float()
        pos_t = torch.from_numpy(pos_patch).unsqueeze(0).float()
        neg_t = torch.from_numpy(neg_patch).unsqueeze(0).float()

        # 数据增强
        if self.transform:
            anchor_t = self.transform(anchor_t)
            pos_t = self.transform(pos_t)
            neg_t = self.transform(neg_t)

        focus_z = z_positions[focus_idx]

        return {
            'anchor': anchor_t,
            'positive': pos_t,
            'negative': neg_t,
            'z_anchor': float(z_anchor),
            'z_pos': float(z_pos),
            'z_neg': float(z_neg),
            'dz_pos': float(abs(z_anchor - z_pos)),
            'dz_neg': float(abs(z_anchor - z_neg)),
            'focus_z': float(focus_z)
        }


class ZStackSequenceDataset(Dataset):
    """
    Z-stack序列数据集（用于RL训练时的环境初始化和评估）
    每次返回完整的Z-stack序列
    启动时预加载所有数据到内存，避免反复磁盘IO
    """

    def __init__(self, data_dir: str, patch_size: int = 224, seed: int = 42):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.files = sorted(self.data_dir.glob("*.npz"))
        self.rng = np.random.default_rng(seed)

        if len(self.files) == 0:
            raise FileNotFoundError(f"数据目录 {data_dir} 中未找到.npz文件")

        # 预加载所有数据到内存
        self.cached_data = []
        total_bytes = 0
        for i, f in enumerate(self.files):
            data = np.load(f)
            entry = {
                'images': data['images'],
                'z_positions': data['z_positions'],
                'focus_index': int(data['focus_index'])
            }
            self.cached_data.append(entry)
            total_bytes += entry['images'].nbytes
            if (i + 1) % 20 == 0:
                print(f"  预加载(Seq): {i+1}/{len(self.files)} ({total_bytes/1e9:.1f} GB)")
        print(f"  预加载(Seq)完成: {len(self.cached_data)} 个文件, {total_bytes/1e9:.2f} GB")

    def __len__(self):
        return len(self.cached_data)

    def __getitem__(self, idx):
        entry = self.cached_data[idx]
        images = entry['images']         # (N_z, H, W)
        z_positions = entry['z_positions']
        focus_index = entry['focus_index']

        # 随机裁剪patch（所有z层使用相同位置）
        _, H, W = images.shape
        top = self.rng.integers(0, max(1, H - self.patch_size))
        left = self.rng.integers(0, max(1, W - self.patch_size))
        patches = images[:, top:top + self.patch_size,
                         left:left + self.patch_size]

        return {
            'images': torch.from_numpy(patches).unsqueeze(1).float(),  # (N_z, 1, H, W)
            'z_positions': torch.from_numpy(z_positions.copy()).float(),
            'focus_index': focus_index
        }


def create_dataloaders(config_path: str = "config/default.yaml"):
    """
    创建PI-CL训练和验证数据加载器

    参数:
        config_path: 配置文件路径
    返回:
        train_loader, val_loader
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg['data']
    picl_cfg = cfg['picl']

    train_dataset = ZStackDataset(
        data_dir=cfg['paths']['synthetic_dir'],
        patch_size=data_cfg['patch_size'],
        patches_per_image=data_cfg['patches_per_image'],
        delta_z_pos=picl_cfg['delta_z_pos'],
        delta_z_neg_min=picl_cfg['delta_z_neg_min'],
        split='train',
        train_ratio=data_cfg['train_ratio']
    )

    val_dataset = ZStackDataset(
        data_dir=cfg['paths']['synthetic_dir'],
        patch_size=data_cfg['patch_size'],
        patches_per_image=data_cfg['patches_per_image'],
        delta_z_pos=picl_cfg['delta_z_pos'],
        delta_z_neg_min=picl_cfg['delta_z_neg_min'],
        split='val',
        train_ratio=data_cfg['train_ratio']
    )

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

    return train_loader, val_loader
