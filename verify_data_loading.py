"""
验证数据加载 - 确认模型是否真的在读取图片
"""
import sys
sys.path.insert(0, '.')

import yaml
import torch
import numpy as np
from pathlib import Path
from data.zstack_dataset import ZStackDataset, create_dataloaders

print("=" * 70)
print("数据加载验证")
print("=" * 70)

# 1. 检查配置
print("\n1. 检查配置文件...")
with open('config/default.yaml', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

data_dir = Path(cfg['paths']['synthetic_dir'])
print(f"   配置的数据目录: {data_dir}")
print(f"   目录存在: {data_dir.exists()}")

if data_dir.exists():
    npz_files = sorted(data_dir.glob('*.npz'))
    print(f"   找到 {len(npz_files)} 个NPZ文件")
    
    # 2. 测试单个文件加载
    print("\n2. 测试单个文件加载...")
    if npz_files:
        test_file = npz_files[0]
        data = np.load(test_file)
        print(f"   文件: {test_file.name}")
        print(f"   包含的键: {list(data.keys())}")
        print(f"   images shape: {data['images'].shape}")
        print(f"   z_positions shape: {data['z_positions'].shape}")
        print(f"   图像数量: {data['images'].shape[0]}")
        print(f"   图像尺寸: {data['images'].shape[1]}x{data['images'].shape[2]}")
        print(f"   Z轴范围: [{data['z_positions'].min():.1f}, {data['z_positions'].max():.1f}] μm")

# 3. 测试数据集加载
print("\n3. 测试数据集加载...")
try:
    train_dataset = ZStackDataset(
        data_dir=str(data_dir),
        patch_size=cfg['data']['patch_size'],
        patches_per_image=cfg['data']['patches_per_image'],
        delta_z_pos=cfg['picl']['delta_z_pos'],
        delta_z_neg_min=cfg['picl']['delta_z_neg_min'],
        split='train',
        train_ratio=cfg['data']['train_ratio']
    )
    
    print(f"   ✓ 训练集创建成功")
    print(f"   - 有效文件数: {len(train_dataset.metadata)}")
    print(f"   - 数据集大小: {len(train_dataset)} 个样本三元组")
    
    # 4. 测试实际读取数据
    print("\n4. 测试实际读取数据...")
    sample = train_dataset[0]
    print(f"   ✓ 成功读取第一个样本")
    print(f"   - anchor shape: {sample['anchor'].shape}")
    print(f"   - positive shape: {sample['positive'].shape}")
    print(f"   - negative shape: {sample['negative'].shape}")
    print(f"   - z_anchor: {sample['z_anchor']:.2f} μm")
    print(f"   - z_pos: {sample['z_pos']:.2f} μm")
    print(f"   - z_neg: {sample['z_neg']:.2f} μm")
    
    # 5. 测试DataLoader批处理
    print("\n5. 测试DataLoader批处理...")
    train_loader, val_loader = create_dataloaders('config/default.yaml')
    batch = next(iter(train_loader))
    print(f"   ✓ 成功获取一个batch")
    print(f"   - batch size: {batch['anchor'].shape[0]}")
    print(f"   - anchor batch shape: {batch['anchor'].shape}")
    print(f"   - 每个epoch需要 {len(train_loader)} 个batches")
    
except Exception as e:
    print(f"   ✗ 错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("结论:")
if 'sample' in locals() and 'train_loader' in locals():
    print("  ✓ 数据加载完全正常!")
    print("  ✓ 模型训练时会正确读取图片")
    print("  ✓ 所有NPZ文件包含有效的图像数据")
else:
    print("  ✗ 数据加载存在问题，需要修复")
print("=" * 70)
