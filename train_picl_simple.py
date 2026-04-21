"""
简化版PI-CL训练 - 适配CPU和小数据集
"""
import sys
sys.path.insert(0, '.')

import yaml
import torch
import numpy as np
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from models.encoder import PICLEncoder
from models.residual_net import ResidualNet
from losses.picl_loss import PICLLoss
from data.zstack_dataset import create_dataloaders

def main():
    # 加载配置
    with open('config/newdata.yaml', 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg.get('device', 'cpu'))
    print(f"设备: {device}")
    
    # 创建目录
    ckpt_dir = Path(cfg['paths']['checkpoint_dir'])
    ckpt_dir.mkdir(exist_ok=True)
    
    # 数据加载
    print("加载数据...")
    train_loader, val_loader = create_dataloaders('config/newdata.yaml')
    print(f"训练集: {len(train_loader.dataset)}, 验证集: {len(val_loader.dataset)}")
    
    # 简化模型:使用更小的backbone
    print("创建模型...")
    encoder = PICLEncoder(
        backbone='resnet18',
        feature_dim=cfg['picl']['feature_dim'],
        proj_dims=cfg['picl']['proj_dims'],
        pretrained=True
    ).to(device)
    
    residual_net = ResidualNet(
        hidden_dim=cfg['picl']['residual_hidden']
    ).to(device)
    
    # 损失函数
    criterion = PICLLoss(
        residual_net=residual_net,
        alpha1=cfg['picl']['alpha1'],
        alpha2=cfg['picl']['alpha2'],
        alpha3=cfg['picl']['alpha3'],
        temperature=cfg['picl']['temperature'],
        mono_margin=cfg['picl']['mono_margin'],
        order_margin=cfg['picl']['order_margin'],
        wavelength=cfg['optics']['wavelength'],
        NA=cfg['optics']['NA'],
        n=cfg['optics']['n']
    ).to(device)
    
    # 优化器
    params = list(encoder.parameters()) + list(residual_net.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg['picl']['lr'],
                                  weight_decay=cfg['picl']['weight_decay'])
    
    # 训练循环
    print(f"\n开始训练,共 {cfg['picl']['epochs']} epochs")
    print("=" * 60)
    
    best_val_loss = float('inf')
    
    for epoch in range(cfg['picl']['epochs']):
        encoder.train()
        total_loss = 0
        n_batches = 0
        
        for batch in train_loader:
            anchor = batch['anchor'].float().to(device)
            positive = batch['positive'].float().to(device)
            negative = batch['negative'].float().to(device)

            feat_a, proj_a = encoder(anchor)
            feat_p, proj_p = encoder(positive)
            feat_n, proj_n = encoder(negative)

            loss, loss_dict = criterion(
                proj_a, proj_p, proj_n,
                feat_a, feat_p, feat_n,
                batch['z_anchor'].to(device), batch['z_pos'].to(device), batch['z_neg'].to(device),
                batch['dz_pos'].to(device), batch['dz_neg'].to(device)
            )
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / max(n_batches, 1)
        
        # 验证
        encoder.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                anchor = batch['anchor'].float().to(device)
                positive = batch['positive'].float().to(device)
                negative = batch['negative'].float().to(device)

                feat_a, proj_a = encoder(anchor)
                feat_p, proj_p = encoder(positive)
                feat_n, proj_n = encoder(negative)

                loss, _ = criterion(
                    proj_a, proj_p, proj_n,
                    feat_a, feat_p, feat_n,
                    batch['z_anchor'].to(device), batch['z_pos'].to(device), batch['z_neg'].to(device),
                    batch['dz_pos'].to(device), batch['dz_neg'].to(device)
                )
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / max(val_batches, 1)
        
        # 打印进度
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{cfg['picl']['epochs']} | "
                  f"Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'encoder_state_dict': encoder.state_dict(),
                'residual_net_state_dict': residual_net.state_dict(),
                'val_loss': best_val_loss,
            }, ckpt_dir / 'picl_best.pth')
            print(f"  ✓ 保存最佳模型 (Val Loss: {best_val_loss:.4f})")
    
    print("\n" + "=" * 60)
    print(f"训练完成! 最佳验证损失: {best_val_loss:.4f}")
    print(f"模型已保存至: {ckpt_dir / 'picl_best.pth'}")

if __name__ == '__main__':
    main()
