"""
过滤低质量数据，只保留有组织、完整的Z-stack
"""
# 添加项目路径
import sys
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')
from utils.metrics import brenner_gradient
import numpy as np
from pathlib import Path
import shutil

def filter_quality_data():
    source_dir = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data\real')
    output_dir = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data\real_filtered')
    output_dir.mkdir(exist_ok=True)
    
    files = sorted(source_dir.glob('sample_*.npz'))
    
    print("=" * 70)
    print("数据质量过滤")
    print("=" * 70)
    print(f"\n源目录: {source_dir}")
    print(f"输出目录: {output_dir}")
    print(f"总文件数: {len(files)}")
    
    keep = 0
    reject = 0
    reject_reasons = {
        'low_contrast': 0,
        'edge_focus': 0,
        'flat': 0
    }
    
    # 阈值设置
    MIN_CONTRAST_RANGE = 0.05  # 最小对比度变化
    MIN_BRENNER_RANGE = 0.1    # 最小Brenner变化
    EDGE_MARGIN = 3            # 边缘余量
    
    for i, f in enumerate(files):
        if (i+1) % 50 == 0 or i == 0:
            print(f"处理进度: {i+1}/{len(files)}")
        
        try:
            data = np.load(f)
            images = data['images']
            focus_idx = int(data['focus_index'])
            n_z = len(images)
            
            # 计算Brenner分数
            brenner = np.array([brenner_gradient(img) for img in images])
            brenner_norm = brenner / (brenner.max() + 1e-10)
            brenner_range = brenner_norm.max() - brenner_norm.min()
            
            # 分析对比度
            contrasts = [img.std() for img in images]
            contrast_range = max(contrasts) - min(contrasts)
            
            # 判断质量
            reason = None
            
            if brenner_range < MIN_BRENNER_RANGE or contrast_range < MIN_CONTRAST_RANGE:
                reason = 'low_contrast'
            elif focus_idx < EDGE_MARGIN or focus_idx > n_z - EDGE_MARGIN - 1:
                reason = 'edge_focus'
            
            if reason:
                reject += 1
                reject_reasons[reason] += 1
            else:
                shutil.copy2(f, output_dir / f.name)
                keep += 1
                
        except Exception as e:
            print(f"  处理失败 {f.name}: {e}")
            reject += 1
    
    # 统计
    print(f"\n过滤结果:")
    print(f"  保留: {keep}/{len(files)} ({keep/len(files)*100:.1f}%)")
    print(f"  拒绝: {reject}/{len(files)} ({reject/len(files)*100:.1f}%)")
    print(f"\n拒绝原因:")
    for reason, count in reject_reasons.items():
        print(f"  {reason}: {count}个")
    
    print(f"\n保留文件已保存至: {output_dir}")

if __name__ == '__main__':
    filter_quality_data()
