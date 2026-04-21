"""
阶段一：PI-CL 预训练脚本
训练物理信息对比学习编码器，学习离焦感知特征表征
"""
import os
import sys
import time
import yaml
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from models.encoder import PICLEncoder
from models.residual_net import ResidualNet
from losses.picl_loss import PICLLoss
from data.zstack_dataset import create_dataloaders


def cosine_scheduler(optimizer, base_lr, min_lr, epochs, warmup_epochs,
                     current_epoch):
    """余弦退火学习率调度（含warmup）"""
    if current_epoch < warmup_epochs:
        lr = base_lr * (current_epoch + 1) / warmup_epochs
    else:
        progress = (current_epoch - warmup_epochs) / (epochs - warmup_epochs)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def train_one_epoch(encoder, criterion, train_loader, optimizer, device, epoch,
                    grad_accum_steps=4):
    """训练一个epoch（支持梯度累积以增大等效batch size）"""
    encoder.train()
    total_loss = 0
    loss_components = {'contrast': 0, 'mono': 0, 'otf': 0, 'order': 0}
    num_batches = 0
    optimizer.zero_grad()

    for batch in train_loader:
        anchor = batch['anchor'].to(device)
        positive = batch['positive'].to(device)
        negative = batch['negative'].to(device)
        z_anchor = batch['z_anchor'].to(device)
        z_pos = batch['z_pos'].to(device)
        z_neg = batch['z_neg'].to(device)
        dz_pos = batch['dz_pos'].to(device)
        dz_neg = batch['dz_neg'].to(device)

        # 前向传播
        feat_a, proj_a = encoder(anchor)
        feat_p, proj_p = encoder(positive)
        feat_n, proj_n = encoder(negative)

        # 计算损失
        loss, loss_dict = criterion(
            proj_a, proj_p, proj_n,
            feat_a, feat_p, feat_n,
            z_anchor, z_pos, z_neg,
            dz_pos, dz_neg
        )
        # 梯度累积：损失除以累积步数
        scaled_loss = loss / grad_accum_steps

        # 反向传播（累积梯度）
        scaled_loss.backward()

        total_loss += loss.item()
        for k in loss_components:
            loss_components[k] += loss_dict.get(k, 0)
        num_batches += 1

        # 每grad_accum_steps步执行一次优化器更新
        if num_batches % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

    # 处理尾部不足一个累积周期的梯度
    if num_batches % grad_accum_steps != 0:
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

    avg_loss = total_loss / max(num_batches, 1)
    avg_components = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
    return avg_loss, avg_components


@torch.no_grad()
def validate(encoder, criterion, val_loader, device):
    """验证"""
    encoder.eval()
    total_loss = 0
    num_batches = 0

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

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def main(args):
    # ---------- 加载配置 ----------
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    picl_cfg = cfg['picl']
    optics_cfg = cfg['optics']
    device = torch.device(cfg['device'] if torch.cuda.is_available() else 'cpu')

    # 设置随机种子
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg['seed'])

    print(f"设备: {device}")
    print(f"骨干网络: {picl_cfg['backbone']}")

    # ---------- 创建目录 ----------
    ckpt_dir = Path(cfg['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg['paths']['log_dir']) / 'picl'
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))

    # ---------- 数据加载 ----------
    print("加载数据...")
    train_loader, val_loader = create_dataloaders(args.config)
    print(f"训练集大小: {len(train_loader.dataset)}, 验证集大小: {len(val_loader.dataset)}")

    # ---------- 模型 ----------
    encoder = PICLEncoder(
        backbone=picl_cfg['backbone'],
        feature_dim=picl_cfg['feature_dim'],
        proj_dims=picl_cfg['proj_dims'],
        pretrained=True
    ).to(device)

    residual_net = ResidualNet(
        hidden_dim=picl_cfg['residual_hidden']
    ).to(device)

    # ---------- 损失函数 ----------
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

    # ---------- 优化器 ----------
    params = list(encoder.parameters()) + list(residual_net.parameters())
    optimizer = optim.AdamW(params, lr=picl_cfg['lr'],
                            weight_decay=picl_cfg['weight_decay'])

    # ---------- 训练循环 ----------
    best_val_loss = float('inf')
    print(f"\n开始PI-CL预训练，共 {picl_cfg['epochs']} epochs...")

    for epoch in range(picl_cfg['epochs']):
        t0 = time.time()

        # 学习率调度
        lr = cosine_scheduler(
            optimizer, picl_cfg['lr'], picl_cfg['min_lr'],
            picl_cfg['epochs'], picl_cfg['warmup_epochs'], epoch
        )

        # 训练（梯度累积，等效batch_size = batch_size × grad_accum_steps）
        grad_accum_steps = picl_cfg.get('grad_accum_steps', 4)
        train_loss, train_components = train_one_epoch(
            encoder, criterion, train_loader, optimizer, device, epoch,
            grad_accum_steps=grad_accum_steps
        )

        # 验证
        val_loss = validate(encoder, criterion, val_loader, device)

        elapsed = time.time() - t0

        # 记录日志
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('LR', lr, epoch)
        for k, v in train_components.items():
            writer.add_scalar(f'Loss_component/{k}', v, epoch)

        # 打印进度
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:3d}/{picl_cfg['epochs']} | "
                  f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"LR: {lr:.6f} | Time: {elapsed:.1f}s")
            print(f"  L_con: {train_components['contrast']:.4f} | "
                  f"L_mono: {train_components['mono']:.4f} | "
                  f"L_otf: {train_components['otf']:.4f} | "
                  f"L_order: {train_components['order']:.4f}")

        # 保存最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'encoder_state_dict': encoder.state_dict(),
                'residual_net_state_dict': residual_net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': cfg
            }, ckpt_dir / 'picl_best.pth')

        # 定期保存
        if (epoch + 1) % 50 == 0:
            torch.save({
                'epoch': epoch,
                'encoder_state_dict': encoder.state_dict(),
                'residual_net_state_dict': residual_net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': cfg
            }, ckpt_dir / f'picl_epoch{epoch + 1}.pth')

    writer.close()
    print(f"\nPI-CL预训练完成！最优验证损失: {best_val_loss:.4f}")
    print(f"模型已保存至: {ckpt_dir / 'picl_best.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PI-CL 预训练")
    parser.add_argument("--config", default="config/default.yaml",
                        help="配置文件路径")
    args = parser.parse_args()
    main(args)
