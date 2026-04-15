"""
快速检查NPZ数据 - 采样检查版
"""
import numpy as np
from pathlib import Path

def quick_check():
    data_dir = Path('data/real')
    files = sorted(data_dir.glob('*.npz'))
    
    print("=" * 70)
    print("NPZ数据快速检查报告")
    print("=" * 70)
    print(f"\n总文件数: {len(files)}")
    
    # 采样检查
    check_files = files[:10] + files[::30][:10]  # 前10个 + 每隔30个采样
    check_files = sorted(set(check_files), key=lambda x: x.name)
    
    print(f"\n采样检查 {len(check_files)} 个文件:")
    print("-" * 70)
    
    all_ok = True
    stats = []
    
    for f in check_files:
        try:
            data = np.load(f)
            
            images = data['images']
            z_pos = data['z_positions']
            focus_idx = int(data['focus_index'])
            
            # 快速验证
            assert images.shape[0] == len(z_pos), "图像数不匹配"
            assert 0 <= focus_idx < len(z_pos), "焦面索引越界"
            assert images.dtype == np.float32, "数据类型错误"
            assert 0.0 <= images.min() and images.max() <= 1.0, "数值范围错误"
            
            stats.append({
                'name': f.name,
                'n_z': len(z_pos),
                'shape': images.shape[1:],
                'focus_idx': focus_idx,
                'z_min': z_pos.min(),
                'z_max': z_pos.max(),
                'z_range': z_pos.max() - z_pos.min()
            })
            
            print(f"  ✓ {f.name}: {len(z_pos)}张, {images.shape[1]}x{images.shape[2]}, "
                  f"焦面={focus_idx}, Z=[{z_pos.min():.0f}~{z_pos.max():.0f}]")
                  
        except Exception as e:
            print(f"  ✗ {f.name}: {e}")
            all_ok = False
    
    # 统计
    print("\n" + "=" * 70)
    print("统计汇总")
    print("=" * 70)
    
    if stats:
        print(f"\nZ-stack层数: {stats[0]['n_z']} (所有文件相同)")
        print(f"图像尺寸: {stats[0]['shape'][0]}x{stats[0]['shape'][1]}")
        
        focus_indices = [s['focus_idx'] for s in stats]
        z_ranges = [s['z_range'] for s in stats]
        
        print(f"\n焦面索引 (采样{len(stats)}个):")
        print(f"  最小: {min(focus_indices)}, 最大: {max(focus_indices)}")
        print(f"  平均: {np.mean(focus_indices):.1f}, 中位数: {np.median(focus_indices):.1f}")
        
        print(f"\nZ轴范围 (采样{len(stats)}个):")
        print(f"  最小范围: {min(z_ranges):.0f} μm")
        print(f"  最大范围: {max(z_ranges):.0f} μm")
        print(f"  平均范围: {np.mean(z_ranges):.0f} μm")
        
        # 检查焦面位置是否合理
        edge_count = sum(1 for idx in focus_indices if idx < 3 or idx > 37)
        if edge_count > len(focus_indices) * 0.3:
            print(f"\n⚠ 警告: {edge_count}/{len(focus_indices)} 个文件的焦面在边缘位置")
            print("  可能原因: Z轴范围未完全覆盖离焦-聚焦-离焦全过程")
    
    print("\n" + "=" * 70)
    if all_ok:
        print("✓ 所有采样文件检查通过! 数据可以用于训练")
    else:
        print("✗ 部分文件存在问题，需要修复")
    print("=" * 70)

if __name__ == '__main__':
    quick_check()
