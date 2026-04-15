"""
批量处理1604组新数据
从 E:\FullScan_20260408_181405 转换到 E:/data
"""
import os
import re
import sys
import numpy as np
from pathlib import Path
from PIL import Image
import time

# 添加项目路径
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')
from utils.metrics import brenner_gradient, sharpness_spatial_variance


def parse_filename(filename: str) -> dict:
    """从文件名解析 idx 和 z 位置"""
    stem = Path(filename).stem
    
    # 提取 scan 编号
    idx_match = re.search(r'scan_(\d+)', stem)
    if not idx_match:
        return None
    idx = int(idx_match.group(1))
    
    # 提取 z 位置
    z_match = re.search(r'z(-?\d+\.?\d*)', stem)
    if not z_match:
        return None
    z = float(z_match.group(1))
    
    return {'idx': idx, 'z': z, 'filename': filename}


def process_one_folder(folder_path: Path, output_dir: Path, sample_idx: int) -> bool:
    """处理单个mc文件夹"""
    try:
        # 查找PNG文件
        png_files = list(folder_path.glob("*.png"))
        if len(png_files) == 0:
            return False
        
        # 解析文件名
        entries = []
        for f in png_files:
            parsed = parse_filename(f.name)
            if parsed:
                parsed['path'] = f
                entries.append(parsed)
        
        if len(entries) == 0:
            return False
        
        # 排序
        entries.sort(key=lambda e: e['idx'])
        
        # 加载图像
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
        
        # 简化处理：只计算Brenner找焦面，不计算SSV（加快速度）
        brenner_scores = np.array([brenner_gradient(img) for img in images])
        focus_index = int(np.argmax(brenner_scores))
        focus_z_absolute = float(z_positions[focus_index])
        
        # Z相对化
        z_positions_rel = z_positions - focus_z_absolute
        
        # 保存NPZ
        output_path = output_dir / f'sample_{sample_idx:05d}.npz'
        np.savez_compressed(
            output_path,
            images=images,
            z_positions=z_positions_rel,
            focus_index=focus_index,
            focus_z=0.0,
            is_flat=True,
            brenner_scores=brenner_scores,
            focus_z_absolute=focus_z_absolute
        )
        
        return True
        
    except Exception as e:
        print(f"    X 处理失败 {folder_path.name}: {e}")
        return False


def main():
    source_dir = Path(r'E:\FullScan_20260408_181405')
    output_dir = Path(r'E:/data')
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找所有mc文件夹
    mc_folders = sorted([d for d in source_dir.iterdir() if d.is_dir() and d.name.startswith('mc')])
    
    # 从300开始编号（已有300个文件）
    start_idx = 300
    
    # 检查已完成的文件，从中断处继续
    existing_files = list(output_dir.glob('sample_*.npz'))
    if existing_files:
        # 找出最大的编号
        max_idx = 0
        for f in existing_files:
            try:
                num = int(f.stem.split('_')[1])
                if num > max_idx:
                    max_idx = num
            except:
                pass
        if max_idx >= start_idx:
            start_idx = max_idx + 1
            # 跳过已处理的文件夹
            skip_count = start_idx - 300
            mc_folders = mc_folders[skip_count:]
            print(f"检测到已完成 {skip_count} 个，从 sample_{start_idx:05d}.npz 继续")
    
    print("=" * 70)
    print("批量处理新数据（断点续传）")
    print("=" * 70)
    print(f"\n源目录: {source_dir}")
    print(f"输出目录: {output_dir}")
    print(f"剩余 {len(mc_folders)} 个mc文件夹待处理")
    if mc_folders:
        print(f"文件编号: sample_{start_idx:05d}.npz ~ sample_{start_idx+len(mc_folders)-1:05d}.npz")
    
    success_count = 0
    fail_count = 0
    start_time = time.time()
    
    for i, folder in enumerate(mc_folders):
        sample_idx = start_idx + i
        
        if (i + 1) % 50 == 0 or i == 0:
            elapsed = time.time() - start_time
            speed = (i + 1) / max(elapsed / 60, 0.01)
            remaining = (len(mc_folders) - i - 1) / max(speed, 0.01)
            print(f"进度: {i+1}/{len(mc_folders)} ({(i+1)/len(mc_folders)*100:.1f}%) - 成功:{success_count} 失败:{fail_count} - 速度:{speed:.0f}/分 - 剩余:{remaining:.0f}分")
        
        if process_one_folder(folder, output_dir, sample_idx):
            success_count += 1
        else:
            fail_count += 1
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("处理完成")
    print("=" * 70)
    print(f"本次处理: {len(mc_folders)} 个")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"总耗时: {elapsed/60:.1f} 分钟")
    print(f"输出目录: {output_dir}")
    print(f"总文件数: {len(list(output_dir.glob('*.npz')))}")


if __name__ == '__main__':
    main()
