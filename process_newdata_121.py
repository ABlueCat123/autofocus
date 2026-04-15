"""
预处理E:\newdata下的121组数据
保存并筛选到 E:\newdata_npz
"""
import os
import re
import sys
import numpy as np
from pathlib import Path
from PIL import Image
import time
import shutil

# 添加项目路径
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')
from utils.metrics import brenner_gradient


def parse_filename(filename: str) -> dict:
    """从文件名解析 idx 和 z 位置"""
    stem = Path(filename).stem
    idx_match = re.search(r'scan_(\d+)', stem)
    if not idx_match:
        return None
    idx = int(idx_match.group(1))
    
    z_match = re.search(r'z(-?\d+\.?\d*)', stem)
    if not z_match:
        return None
    z = float(z_match.group(1))
    
    return {'idx': idx, 'z': z}


def process_and_filter():
    source_dir = Path(r'E:\newdata')
    output_dir = Path(r'E:\newdata_npz')
    output_dir.mkdir(exist_ok=True)
    
    mc_folders = sorted([d for d in source_dir.iterdir() if d.is_dir() and d.name.startswith('mc')])
    
    print("=" * 70)
    print("预处理+筛选 121组新数据")
    print("=" * 70)
    print(f"\n源目录: {source_dir}")
    print(f"输出目录: {output_dir}")
    print(f"找到 {len(mc_folders)} 个mc文件夹")
    
    # 阈值
    MIN_BRENNER_RANGE = 0.1
    MIN_CONTRAST_RANGE = 0.05
    EDGE_MARGIN = 3
    
    keep = 0
    reject = 0
    reject_reasons = {'low_contrast': 0, 'edge_focus': 0}
    start_time = time.time()
    
    for i, folder in enumerate(mc_folders):
        try:
            png_files = list(folder.glob("*.png"))
            if len(png_files) == 0:
                continue
            
            entries = []
            for f in png_files:
                parsed = parse_filename(f.name)
                if parsed:
                    parsed['path'] = f
                    entries.append(parsed)
            
            if len(entries) == 0:
                continue
            
            entries.sort(key=lambda e: e['idx'])
            
            images = []
            z_positions = []
            for e in entries:
                img = Image.open(e['path'])
                arr = np.array(img, dtype=np.float32)
                if arr.ndim == 3:
                    arr = arr.mean(axis=-1)
                amax = arr.max()
                if amax > 0:
                    arr = arr / amax
                images.append(arr)
                z_positions.append(e['z'])
            
            images = np.stack(images, axis=0)
            z_positions = np.array(z_positions, dtype=np.float32)
            
            brenner = np.array([brenner_gradient(img) for img in images])
            focus_index = int(np.argmax(brenner))
            focus_z_absolute = float(z_positions[focus_index])
            z_positions_rel = z_positions - focus_z_absolute
            
            # 质量检查
            brenner_norm = brenner / (brenner.max() + 1e-10)
            brenner_range = brenner_norm.max() - brenner_norm.min()
            contrasts = [img.std() for img in images]
            contrast_range = max(contrasts) - min(contrasts)
            
            reason = None
            if brenner_range < MIN_BRENNER_RANGE or contrast_range < MIN_CONTRAST_RANGE:
                reason = 'low_contrast'
            elif focus_index < EDGE_MARGIN or focus_index >= len(images) - EDGE_MARGIN:
                reason = 'edge_focus'
            
            if reason:
                reject += 1
                reject_reasons[reason] += 1
                print(f"  [{i+1:3d}] {folder.name:6s} X 拒绝: {reason}")
            else:
                npz_path = output_dir / f'sample_{i:05d}.npz'
                np.savez_compressed(
                    npz_path,
                    images=images,
                    z_positions=z_positions_rel,
                    focus_index=focus_index,
                    focus_z=0.0,
                    is_flat=True,
                    brenner_scores=brenner,
                    focus_z_absolute=focus_z_absolute
                )
                keep += 1
                print(f"  [{i+1:3d}] {folder.name:6s} OK 保留: {len(images)}张, 焦面idx={focus_index}")
            
            if (i + 1) % 20 == 0:
                elapsed = time.time() - start_time
                speed = (i + 1) / max(elapsed / 60, 0.01)
                remaining = (len(mc_folders) - i - 1) / max(speed, 0.01)
                print(f"\n... 进度: {i+1}/{len(mc_folders)} - 成功:{keep} 拒绝:{reject} - 速度:{speed:.0f}/分 - 剩余:{remaining:.0f}分\n")
                
        except Exception as e:
            print(f"  [{i+1:3d}] {folder.name:6s} ✗ 错误: {e}")
            reject += 1
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("处理完成")
    print("=" * 70)
    print(f"总处理: {len(mc_folders)} 个")
    print(f"保留: {keep} ({keep/len(mc_folders)*100:.1f}%)")
    print(f"拒绝: {reject} ({reject/len(mc_folders)*100:.1f}%)")
    print(f"拒绝原因:")
    for reason, count in reject_reasons.items():
        print(f"  {reason}: {count}个")
    print(f"总耗时: {elapsed/60:.1f} 分钟")
    print(f"输出目录: {output_dir}")


if __name__ == '__main__':
    process_and_filter()
