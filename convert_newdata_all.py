"""
将E:\newdata下的121组数据全部转换为NPZ（不筛选，全部保留）
新增：SSV曲线、Z_top（不平组织最高点）、is_flat 由 SSV 阈值判定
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
    idx_match = re.search(r'scan_(\d+)', stem)
    if not idx_match:
        return None
    idx = int(idx_match.group(1))
    
    z_match = re.search(r'z(-?\d+\.?\d*)', stem)
    if not z_match:
        return None
    z = float(z_match.group(1))
    
    return {'idx': idx, 'z': z}


def convert_all(ssv_threshold: float = 0.01, ssv_grid_size: int = 4):
    source_dir = Path(r'E:\newdata')
    output_dir = Path(r'E:\newdata_npz_all')
    output_dir.mkdir(parents=True, exist_ok=True)

    mc_folders = sorted([d for d in source_dir.iterdir() if d.is_dir() and d.name.startswith('mc')])

    print("=" * 70)
    print("转换 121组新数据为NPZ（含 SSV / Z_top 双层对焦字段）")
    print("=" * 70)
    print(f"\n源目录: {source_dir}")
    print(f"输出目录: {output_dir}")
    print(f"SSV grid_size={ssv_grid_size}, 平坦阈值={ssv_threshold}")
    print(f"找到 {len(mc_folders)} 个mc文件夹")

    success_count = 0
    fail_count = 0
    is_flat_count = 0
    start_time = time.time()
    
    for i, folder in enumerate(mc_folders):
        try:
            png_files = list(folder.glob("*.png"))
            if len(png_files) == 0:
                fail_count += 1
                continue
            
            entries = []
            for f in png_files:
                parsed = parse_filename(f.name)
                if parsed:
                    parsed['path'] = f
                    entries.append(parsed)
            
            if len(entries) == 0:
                fail_count += 1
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
            
            # 计算Brenner梯度找焦面
            brenner = np.array([brenner_gradient(img) for img in images])
            focus_index = int(np.argmax(brenner))
            focus_z_absolute = float(z_positions[focus_index])

            # Z相对化
            z_positions_rel = z_positions - focus_z_absolute

            # ---------- 新增：SSV曲线 + Z_top 判定 ----------
            ssv_curve = np.array([
                sharpness_spatial_variance(img, grid_size=ssv_grid_size)
                for img in images
            ], dtype=np.float32)

            # Z_top = 在 z_rel > 0 区段内的 SSV 峰值（组织最高点在焦面上方）
            above_mask = z_positions_rel > 0
            if above_mask.any():
                ssv_masked = np.where(above_mask, ssv_curve, -np.inf)
                focus_index_top = int(np.argmax(ssv_masked))
                ssv_peak = float(ssv_curve[focus_index_top])
            else:
                focus_index_top = focus_index
                ssv_peak = 0.0

            # 由 SSV 峰值阈值判定是否为平坦表面
            is_flat = bool(ssv_peak < ssv_threshold)
            if is_flat:
                focus_index_top = focus_index
                z_top = 0.0
                is_flat_count += 1
            else:
                z_top = float(z_positions_rel[focus_index_top])

            height_range = float(z_top)  # z_top - z_flat(=0 相对)

            # 保存NPZ
            npz_path = output_dir / f'sample_{i:05d}.npz'
            np.savez_compressed(
                npz_path,
                images=images,
                z_positions=z_positions_rel,
                focus_index=focus_index,
                focus_z=0.0,
                is_flat=is_flat,
                brenner_scores=brenner,
                focus_z_absolute=focus_z_absolute,
                # 双层对焦新增字段
                ssv_curve=ssv_curve,
                focus_index_top=focus_index_top,
                z_top=z_top,
                ssv_peak=ssv_peak,
                height_range=height_range,
            )
            success_count += 1

            if (i + 1) % 20 == 0 or i == 0:
                elapsed = time.time() - start_time
                speed = (i + 1) / max(elapsed / 60, 0.01)
                remaining = (len(mc_folders) - i - 1) / max(speed, 0.01)
                flat_pct = is_flat_count / max(success_count, 1) * 100
                print(f"进度: {i+1}/{len(mc_folders)} - 成功:{success_count} "
                      f"平坦:{is_flat_count}({flat_pct:.0f}%) 失败:{fail_count} "
                      f"- 速度:{speed:.0f}/分 - 剩余:{remaining:.0f}分")
                
        except Exception as e:
            print(f"  处理失败 {folder.name}: {e}")
            fail_count += 1
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("转换完成")
    print("=" * 70)
    print(f"总处理: {len(mc_folders)} 个")
    print(f"成功: {success_count}")
    print(f"  其中平坦 (SSV峰值<{ssv_threshold}): {is_flat_count}")
    print(f"  其中不平 (含 Z_top): {success_count - is_flat_count}")
    print(f"失败: {fail_count}")
    print(f"总耗时: {elapsed/60:.1f} 分钟")
    print(f"输出目录: {output_dir}")
    print(f"生成文件数: {len(list(output_dir.glob('*.npz')))}")


if __name__ == '__main__':
    convert_all()
