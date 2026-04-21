"""
Convert E:\newdata's 121 mc folders to NPZ — v2.

Changes vs v1 (convert_newdata_all.py):
  - Z_flat uses Laplacian variance of Gaussian-smoothed image (σ=2)
    Reason: raw Brenner was noise-dominated → MAE 6.94 steps against dq.txt.
    LapVar-Gauss-σ=2 → MAE 0.84 steps (8× improvement, validated on mc0..mc31).
  - Z_top uses Gaussian-smoothed SSV argmax in z_rel > 0 region.
    Local-max-sharp-abs variants were tested but gave no improvement on the
    labeled subset; SSV is kept as the dual-layer signal.
  - Additional curves saved for downstream inspection: lapvar_gauss2, ssv_gauss,
    local_max_sharp. (brenner_scores / ssv_curve fields retained for back-compat.)

Output dir: E:\newdata_npz_all_v2  (original E:\newdata_npz_all is NOT touched).
"""
import os
import re
import sys
import numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace
import time

sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')
from utils.metrics import brenner_gradient, sharpness_spatial_variance, local_sharpness_map


def parse_filename(filename):
    stem = Path(filename).stem
    idx_match = re.search(r'scan_(\d+)', stem)
    z_match = re.search(r'z(-?\d+\.?\d*)', stem)
    if not (idx_match and z_match):
        return None
    return {'idx': int(idx_match.group(1)), 'z': float(z_match.group(1))}


def lapvar_gauss(img, sigma=2.0):
    return float(np.var(laplace(gaussian_filter(img, sigma=sigma))))


def ssv_gauss(img, sigma=1.0, grid=8):
    return sharpness_spatial_variance(gaussian_filter(img, sigma=sigma), grid_size=grid)


def local_max_sharpness(img, grid=8):
    return float(local_sharpness_map(img, grid_size=grid).max())


def convert_all(ssv_threshold=0.02, ssv_grid=8, gauss_sigma=2.0):
    source_dir = Path(r'E:\newdata')
    output_dir = Path(r'E:\newdata_npz_all_v2')
    output_dir.mkdir(parents=True, exist_ok=True)

    mc_folders = sorted([d for d in source_dir.iterdir()
                         if d.is_dir() and d.name.startswith('mc')])

    print("=" * 70)
    print("v2: LapVar-Gauss Z_flat + Gaussian-SSV Z_top")
    print("=" * 70)
    print(f"Source: {source_dir}")
    print(f"Output: {output_dir}")
    print(f"LapVar Gaussian σ={gauss_sigma}, SSV grid={ssv_grid}, SSV threshold={ssv_threshold}")
    print(f"Found {len(mc_folders)} mc folders")

    success = fail = is_flat_count = 0
    start = time.time()

    for i, folder in enumerate(mc_folders):
        try:
            png_files = list(folder.glob("*.png"))
            if not png_files:
                fail += 1
                continue

            entries = []
            for f in png_files:
                p = parse_filename(f.name)
                if p:
                    p['path'] = f
                    entries.append(p)
            if not entries:
                fail += 1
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

            # --- Z_flat via LapVar on Gaussian-smoothed image (σ=2) ---
            lapvar_curve = np.array([lapvar_gauss(img, sigma=gauss_sigma) for img in images])
            brenner_curve = np.array([brenner_gradient(img) for img in images])
            focus_index = int(np.argmax(lapvar_curve))
            focus_z_absolute = float(z_positions[focus_index])
            z_positions_rel = z_positions - focus_z_absolute

            # --- Auxiliary curves (for downstream analysis) ---
            ssv_curve = np.array([sharpness_spatial_variance(img, grid_size=ssv_grid)
                                  for img in images], dtype=np.float32)
            ssv_gauss_curve = np.array([ssv_gauss(img, sigma=1.0, grid=ssv_grid)
                                        for img in images], dtype=np.float32)
            local_max_curve = np.array([local_max_sharpness(img, grid=ssv_grid)
                                        for img in images], dtype=np.float32)

            # --- Z_top via SSV-on-Gauss argmax in z_rel > 0 region ---
            above_mask = z_positions_rel > 0
            if above_mask.any():
                ssv_masked = np.where(above_mask, ssv_gauss_curve, -np.inf)
                focus_index_top = int(np.argmax(ssv_masked))
                ssv_peak = float(ssv_gauss_curve[focus_index_top])
            else:
                focus_index_top = focus_index
                ssv_peak = 0.0

            is_flat = bool(ssv_peak < ssv_threshold)
            if is_flat:
                focus_index_top = focus_index
                z_top = 0.0
                is_flat_count += 1
            else:
                z_top = float(z_positions_rel[focus_index_top])

            height_range = float(z_top)  # z_top - z_flat (relative)

            # Save
            npz_path = output_dir / f'sample_{i:05d}.npz'
            np.savez_compressed(
                npz_path,
                images=images,
                z_positions=z_positions_rel,
                focus_index=focus_index,
                focus_z=0.0,
                is_flat=is_flat,
                focus_z_absolute=focus_z_absolute,
                # back-compat
                brenner_scores=brenner_curve,
                ssv_curve=ssv_curve,
                focus_index_top=focus_index_top,
                z_top=z_top,
                ssv_peak=ssv_peak,
                height_range=height_range,
                # v2 additions
                lapvar_gauss2_curve=lapvar_curve,
                ssv_gauss_curve=ssv_gauss_curve,
                local_max_sharp_curve=local_max_curve,
                method_zflat='lapvar_gauss2',
                method_ztop='ssv_gauss_argmax_above',
            )
            success += 1

            if (i + 1) % 20 == 0 or i == 0:
                elapsed = time.time() - start
                speed = (i + 1) / max(elapsed / 60, 0.01)
                remaining = (len(mc_folders) - i - 1) / max(speed, 0.01)
                flat_pct = is_flat_count / max(success, 1) * 100
                print(f"进度: {i+1}/{len(mc_folders)} - 成功:{success} "
                      f"平坦:{is_flat_count}({flat_pct:.0f}%) 失败:{fail} "
                      f"- 速度:{speed:.0f}/分 - 剩余:{remaining:.0f}分")
        except Exception as ex:
            print(f"  处理失败 {folder.name}: {ex}")
            fail += 1

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print(f"完成 耗时{elapsed/60:.1f}分  成功:{success} 失败:{fail} "
          f"平坦:{is_flat_count}({is_flat_count/max(success,1)*100:.0f}%)")


if __name__ == '__main__':
    convert_all()
