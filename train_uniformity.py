"""
均匀性头训练脚本
冻结PI-CL编码器骨干，训练UniformityHead预测清晰度空间均匀性
标签 = 1 - normalize(SSV)
"""
import os
import yaml
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

from models.encoder import PICLEncoder
from models.uniformity_head import UniformityHead


class UniformityDataset(Dataset):
    """
    均匀性训练数据集
    从混合Z-stack数据加载图像和SSV标签
    """

    def __init__(self, data_dir, patch_size=224, split='train',
                 train_ratio=0.8, seed=42):
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.rng = np.random.default_rng(seed + (0 if split == 'train' else 1))

        all_files = sorted(self.data_dir.glob("*.npz"))
        indices = np.random.default_rng(seed).permutation(len(all_files))
        n_train = int(len(all_files) * train_ratio)

        if split == 'train':
            self.files = [all_files[i] for i in indices[:n_train]]
        else:
            self.files = [all_files[i] for i in indices[n_train:]]

        # 预加载所有数据
        self.samples = []
        for f in self.files:
            data = np.load(f, allow_pickle=True)
            images = data['images']  # (N_z, H, W)
            ssv_curve = data['ssv_curve'] if 'ssv_curve' in data else None

            if ssv_curve is None:
                # 平坦样本: 所有SSV=0 → uniformity=1
                n_z = len(images)
                ssv_curve = np.zeros(n_z)

            # 归一化SSV → uniformity标签
            ssv_max = ssv_curve.max()
            if ssv_max > 0:
                uniformity_labels = 1.0 - ssv_curve / ssv_max
            else:
                uniformity_labels = np.ones(len(ssv_curve))

            for i in range(0, len(images), 5):  # 每5层采样一次
                self.samples.append({
                    'image': images[i],
                    'uniformity': float(uniformity_labels[i])
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = sample['image']
        H, W = image.shape

        # 随机裁剪patch
        top = self.rng.integers(0, max(1, H - self.patch_size))
        left = self.rng.integers(0, max(1, W - self.patch_size))
        patch = image[top:top + self.patch_size, left:left + self.patch_size]

        patch_tensor = torch.from_numpy(patch).unsqueeze(0).float()
        label = torch.tensor([sample['uniformity']], dtype=torch.float32)

        return patch_tensor, label


def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg['device'] if torch.cuda.is_available() else 'cpu')
    dual_cfg = cfg['dual_focus']['uniformity']
    picl_cfg = cfg['picl']

    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    # ---------- 加载冻结的PI-CL编码器 ----------
    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'],
        feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'],
        pretrained=False
    ).to(device)

    ckpt_path = Path(cfg['paths']['checkpoint_dir']) / 'picl_best.pth'
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
        print(f"加载PI-CL编码器: {ckpt_path}")
    else:
        print("警告: 未找到预训练编码器，使用随机初始化")

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # ---------- 均匀性头 ----------
    uniformity_head = UniformityHead(
        feature_dim=picl_cfg['feature_dim'],
        hidden_dim=dual_cfg['hidden_dim']
    ).to(device)

    # ---------- 数据 ----------
    print("加载数据...")
    train_dataset = UniformityDataset(
        cfg['paths']['synthetic_dir'],
        patch_size=cfg['data']['patch_size'],
        split='train'
    )
    val_dataset = UniformityDataset(
        cfg['paths']['synthetic_dir'],
        patch_size=cfg['data']['patch_size'],
        split='val'
    )
    train_loader = DataLoader(train_dataset, batch_size=dual_cfg['batch_size'],
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=dual_cfg['batch_size'],
                            shuffle=False, num_workers=2)
    print(f"训练: {len(train_dataset)}, 验证: {len(val_dataset)}")

    # ---------- 优化器 ----------
    optimizer = optim.Adam(uniformity_head.parameters(), lr=dual_cfg['lr'])
    criterion = nn.MSELoss()

    # ---------- 训练 ----------
    ckpt_dir = Path(cfg['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float('inf')

    print(f"\n开始均匀性头训练，共 {dual_cfg['epochs']} epochs...")

    for epoch in range(dual_cfg['epochs']):
        # 训练
        uniformity_head.train()
        train_loss = 0
        n_batches = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                features = encoder.extract_features(images)

            pred = uniformity_head(features)
            loss = criterion(pred, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        # 验证
        uniformity_head.eval()
        val_loss = 0
        n_val = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                features = encoder.extract_features(images)
                pred = uniformity_head(features)
                val_loss += criterion(pred, labels).item()
                n_val += 1

        avg_train = train_loss / max(n_batches, 1)
        avg_val = val_loss / max(n_val, 1)

        print(f"Epoch {epoch + 1:2d}/{dual_cfg['epochs']} | "
              f"Train: {avg_train:.4f} | Val: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                'uniformity_head_state_dict': uniformity_head.state_dict(),
                'epoch': epoch,
                'val_loss': avg_val
            }, ckpt_dir / 'uniformity_best.pth')

    print(f"\n均匀性头训练完成！最优验证损失: {best_val_loss:.4f}")
    print(f"模型保存至: {ckpt_dir / 'uniformity_best.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练均匀性预测头")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    main(args)
