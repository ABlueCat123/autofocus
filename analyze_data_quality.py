"""
分析数据质量：检测无组织、不完整Z-stack
"""
import numpy as np
from pathlib import Path

def analyze_data_quality():
    data_dir = Path(r'E:/data')
    files = sorted(data_dir.glob('sample_*.npz'))
    
    print("=" * 70)
    print("数据质量分析")
    print("=" * 70)
    print(f"\n总文件数: {len(files)}")
    
    # 采样分析
    sample_files = files[:50] + files[::30][:50]
    sample_files = sorted(set(sample_files), key=lambda x: x.name)
    
    print(f"\n采样分析 {len(sample_files)} 个文件:")
    print("-" * 70)
    
    quality_stats = {
        'good': 0,      # 正常有组织
        'flat': 0,      # 无组织(全均匀)
        'edge_focus': 0, # 焦面在边缘
        'low_contrast': 0  # 低对比度
    }
    
    for f in sample_files:
        try:
            data = np.load(f)
            brenner = data['brenner_scores']
            focus_idx = int(data['focus_index'])
            images = data['images']
            
            # 分析1: Brenner分数的变化趋势
            brenner_norm = brenner / (brenner.max() + 1e-10)
            brenner_range = brenner_norm.max() - brenner_norm.min()
            
            # 分析2: 图像对比度变化
            contrasts = [img.std() for img in images]
            contrast_range = max(contrasts) - min(contrasts)
            
            # 分析3: 是否有明显的清晰度峰值
            peak_ratio = brenner.max() / (brenner.mean() + 1e-10)
            
            # 判断质量
            if brenner_range < 0.1 and peak_ratio < 1.5:
                quality = 'flat'
                note = '无组织(全均匀)'
            elif contrast_range < 0.05:
                quality = 'low_contrast'
                note = '低对比度'
            elif focus_idx < 3 or focus_idx > len(brenner) - 4:
                quality = 'edge_focus'
                note = f'焦面在边缘(idx={focus_idx})'
            else:
                quality = 'good'
                note = f'正常(焦面idx={focus_idx}, 峰值比={peak_ratio:.1f})'
            
            quality_stats[quality] += 1
            
            # 打印几个示例
            if quality_stats[quality] <= 3:
                print(f"  [{quality.upper():4s}] {f.name}: {note}")
                
        except Exception as e:
            print(f"  [ERROR] {f.name}: {e}")
    
    # 统计汇总
    print("\n" + "=" * 70)
    print("质量统计 (采样结果推估总体)")
    print("=" * 70)
    
    total_sampled = sum(quality_stats.values())
    for quality, count in quality_stats.items():
        pct = count / total_sampled * 100
        estimated_total = int(count / total_sampled * len(files))
        
        bar = '█' * int(pct / 2)
        print(f"  {quality:12s}: {count:3d}/{total_sampled} ({pct:5.1f}%) ~ 估计总体: {estimated_total:4d}个 {bar}")
    
    # 警告
    if quality_stats['flat'] > total_sampled * 0.1:
        print(f"\n⚠️  警告: {quality_stats['flat']}/{total_sampled} 样本可能无组织!")
        print("   这些样本的焦面标注是错误的，会影响训练")
    
    if quality_stats['edge_focus'] > total_sampled * 0.3:
        print(f"\n⚠️  警告: {quality_stats['edge_focus']}/{total_sampled} 样本焦面在边缘!")
        print("   说明Z轴扫描范围可能未完整覆盖离焦→聚焦→离焦过程")
    
    # 建议
    print("\n" + "=" * 70)
    print("建议")
    print("=" * 70)
    print("""
1. 过滤无组织样本:
   - 使用 brenner_range < 0.1 作为阈值
   - 或使用 contrast_range < 0.05 作为阈值
   
2. 过滤焦面在边缘的样本:
   - focus_index < 3 或 focus_index > N-4
   
3. 只保留"good"质量的样本用于训练
   
4. 或者重新采集数据:
   - 确保Z轴扫描覆盖完整范围
   - 确保视野中包含组织
""")

if __name__ == '__main__':
    analyze_data_quality()
