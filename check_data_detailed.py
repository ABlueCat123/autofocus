"""
详细检查NPZ数据内容
"""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def check_data_detailed():
    data_dir = Path('data/real')
    files = sorted(data_dir.glob('*.npz'))
    
    print("=" * 70)
    print("NPZ数据详细检查报告")
    print("=" * 70)
    
    print(f"\n总文件数: {len(files)}")
    
    # 统计信息
    all_n_z = []
    all_focus_idx = []
    all_img_shapes = []
    all_z_ranges = []
    
    print("\n逐个文件检查:")
    print("-" * 70)
    
    for i, f in enumerate(files):
        try:
            data = np.load(f)
            
            # 检查必要字段
            required = ['images', 'z_positions', 'focus_index', 'focus_z', 'is_flat']
            missing = [k for k in required if k not in data]
            if missing:
                print(f"  ✗ {f.name}: 缺少字段 {missing}")
                continue
            
            images = data['images']
            z_pos = data['z_positions']
            focus_idx = int(data['focus_index'])
            
            # 验证数据
            if images.shape[0] != len(z_pos):
                print(f"  ✗ {f.name}: 图像数{images.shape[0]} != Z位置数{len(z_pos)}")
                continue
            
            if focus_idx < 0 or focus_idx >= len(z_pos):
                print(f"  ✗ {f.name}: 焦面索引{focus_idx}超出范围[0,{len(z_pos)-1}]")
                continue
            
            # 记录统计
            all_n_z.append(len(z_pos))
            all_focus_idx.append(focus_idx)
            all_img_shapes.append(images.shape)
            all_z_ranges.append((z_pos.min(), z_pos.max()))
            
            if i < 5 or i % 50 == 0:
                print(f"  ✓ {f.name}: {images.shape[0]}张图, {images.shape[1]}x{images.shape[2]}, "
                      f"焦面idx={focus_idx}, Z范围=[{z_pos.min():.0f}, {z_pos.max():.0f}]")
            
        except Exception as e:
            print(f"  ✗ {f.name}: {e}")
    
    # 统计汇总
    print("\n" + "=" * 70)
    print("统计汇总")
    print("=" * 70)
    
    if all_n_z:
        print(f"\nZ-stack层数:")
        print(f"  最小值: {min(all_n_z)}")
        print(f"  最大值: {max(all_n_z)}")
        print(f"  平均值: {np.mean(all_n_z):.1f}")
        
        print(f"\n焦面索引分布:")
        print(f"  最小值: {min(all_focus_idx)}")
        print(f"  最大值: {max(all_focus_idx)}")
        print(f"  平均值: {np.mean(all_focus_idx):.1f}")
        print(f"  中位数: {np.median(all_focus_idx):.1f}")
        
        print(f"\n图像形状:")
        shapes = set(all_img_shapes)
        for shape, count in sorted([(s, all_img_shapes.count(s)) for s in shapes], 
                                   key=lambda x: -x[1])[:5]:
            print(f"  {shape}: {count}个文件")
        
        print(f"\nZ轴范围:")
        z_mins = [r[0] for r in all_z_ranges]
        z_maxs = [r[1] for r in all_z_ranges]
        print(f"  最小Z: {min(z_mins):.0f} μm")
        print(f"  最大Z: {max(z_maxs):.0f} μm")
        print(f"  平均范围: {np.mean([r[1]-r[0] for r in all_z_ranges]):.0f} μm")
    
    # 绘制焦面索引分布
    print("\n生成诊断图...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 焦面索引分布
    axes[0].hist(all_focus_idx, bins=30, color='blue', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('焦面索引')
    axes[0].set_ylabel('频率')
    axes[0].set_title('焦面索引分布')
    axes[0].axvline(x=np.mean(all_focus_idx), color='red', linestyle='--', 
                    label=f'平均值={np.mean(all_focus_idx):.1f}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Z轴范围分布
    z_ranges = [r[1] - r[0] for r in all_z_ranges]
    axes[1].hist(z_ranges, bins=30, color='green', alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Z轴范围 (μm)')
    axes[1].set_ylabel('频率')
    axes[1].set_title('Z轴范围分布')
    axes[1].axvline(x=np.mean(z_ranges), color='red', linestyle='--',
                    label=f'平均值={np.mean(z_ranges):.0f} μm')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = Path('figures/data_check_report.png')
    save_path.parent.mkdir(exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"诊断图已保存: {save_path}")
    
    print("\n" + "=" * 70)
    print("✓ 数据检查完成!")
    print("=" * 70)

if __name__ == '__main__':
    check_data_detailed()
