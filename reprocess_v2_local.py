"""
In-place reprocess of existing NPZ files using v2 algorithm (LapVar-Gauss Z_flat,
Gaussian-SSV Z_top). Uses the images array stored inside each npz, no PNG re-read.

Input:  C:\...\data_local\newdata_npz_all\sample_*.npz
Output: C:\...\data_local\newdata_npz_all_v2\sample_*.npz
"""
import sys
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')

import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, laplace
import time
from utils.metrics import brenner_gradient, sharpness_spatial_variance, local_sharpness_map

SRC = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all')
DST = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
DST.mkdir(parents=True, exist_ok=True)

SSV_THRESH = 0.02
SSV_GRID = 8
GAUSS_SIGMA = 2.0
# Constrain Z_top search to a window above Z_flat (smaller idx = higher z).
# Rationale: human annotations (dq.txt) show dual-layer separation is ≤ 2 steps
# for this tissue type. Unconstrained SSV argmax drifts to far edges in flat
# samples. Window = 5 is generous for future samples with larger height range.
ZTOP_WINDOW = 5


def lapvar_gauss(img, sigma=GAUSS_SIGMA):
    return float(np.var(laplace(gaussian_filter(img, sigma=sigma))))


def ssv_gauss(img, sigma=1.0, grid=SSV_GRID):
    return sharpness_spatial_variance(gaussian_filter(img, sigma=sigma), grid_size=grid)


def local_max_sharp(img, grid=SSV_GRID):
    return float(local_sharpness_map(img, grid_size=grid).max())


def reprocess(src_path, dst_path):
    d = np.load(src_path)
    images = d['images']  # (N, H, W)
    n = len(images)

    # Reconstruct absolute z_positions from stored relative + focus_z_absolute
    z_rel_old = d['z_positions']
    focus_abs_old = float(d['focus_z_absolute'])
    z_abs = z_rel_old + focus_abs_old

    # v2 Z_flat
    lapvar_curve = np.array([lapvar_gauss(img) for img in images], dtype=np.float32)
    brenner_curve = np.array([brenner_gradient(img) for img in images], dtype=np.float32)
    focus_index = int(np.argmax(lapvar_curve))
    focus_z_abs_new = float(z_abs[focus_index])
    z_rel_new = z_abs - focus_z_abs_new

    # Auxiliary curves
    ssv_curve = np.array([sharpness_spatial_variance(img, grid_size=SSV_GRID) for img in images],
                         dtype=np.float32)
    ssv_gauss_curve = np.array([ssv_gauss(img) for img in images], dtype=np.float32)
    local_max_curve = np.array([local_max_sharp(img) for img in images], dtype=np.float32)

    # v2 Z_top: Gaussian-SSV argmax in window [focus_index - ZTOP_WINDOW, focus_index - 1]
    lo = max(0, focus_index - ZTOP_WINDOW)
    hi = focus_index  # exclusive
    if lo < hi:
        ssv_window = ssv_gauss_curve[lo:hi]
        local_idx = int(np.argmax(ssv_window))
        focus_index_top = lo + local_idx
        ssv_peak = float(ssv_window[local_idx])
    else:
        focus_index_top = focus_index
        ssv_peak = 0.0

    is_flat = bool(ssv_peak < SSV_THRESH)
    if is_flat:
        focus_index_top = focus_index
        z_top = 0.0
    else:
        z_top = float(z_rel_new[focus_index_top])

    height_range = float(z_top)

    np.savez_compressed(
        dst_path,
        images=images,
        z_positions=z_rel_new,
        focus_index=focus_index,
        focus_z=0.0,
        is_flat=is_flat,
        focus_z_absolute=focus_z_abs_new,
        # back-compat
        brenner_scores=brenner_curve,
        ssv_curve=ssv_curve,
        focus_index_top=focus_index_top,
        z_top=z_top,
        ssv_peak=ssv_peak,
        height_range=height_range,
        # v2
        lapvar_gauss2_curve=lapvar_curve,
        ssv_gauss_curve=ssv_gauss_curve,
        local_max_sharp_curve=local_max_curve,
        method_zflat='lapvar_gauss2',
        method_ztop='ssv_gauss_argmax_in_window',
        ztop_window=ZTOP_WINDOW,
    )
    return {
        'old_focus_idx': int(d['focus_index']),
        'new_focus_idx': focus_index,
        'old_top_idx': int(d['focus_index_top']),
        'new_top_idx': focus_index_top,
        'old_is_flat': bool(d['is_flat']),
        'new_is_flat': is_flat,
        'old_ssv_peak': float(d['ssv_peak']),
        'new_ssv_peak': ssv_peak,
    }


def main():
    files = sorted(SRC.glob('sample_*.npz'))
    print(f"Reprocessing {len(files)} files → {DST}")
    results = []
    t0 = time.time()
    for i, f in enumerate(files):
        r = reprocess(f, DST / f.name)
        r['name'] = f.name
        results.append(r)
        if (i + 1) % 8 == 0 or i + 1 == len(files):
            elapsed = time.time() - t0
            print(f"  {i+1}/{len(files)} done  ({elapsed:.0f}s)")

    print(f"\nTotal: {time.time()-t0:.0f}s")

    # Summary
    n_flip_flat = sum(1 for r in results if r['old_is_flat'] != r['new_is_flat'])
    idx_changed = sum(1 for r in results if r['old_focus_idx'] != r['new_focus_idx'])
    print(f"focus_index changed for {idx_changed}/{len(results)} samples")
    print(f"is_flat flag flipped for {n_flip_flat}/{len(results)} samples")
    print(f"\nDetailed:")
    print(f"{'name':<22} {'old_f':<6}{'new_f':<6}{'old_t':<6}{'new_t':<6}{'old_flat':<9}{'new_flat':<9}")
    for r in results:
        print(f"{r['name']:<22} {r['old_focus_idx']:<6}{r['new_focus_idx']:<6}"
              f"{r['old_top_idx']:<6}{r['new_top_idx']:<6}"
              f"{str(r['old_is_flat']):<9}{str(r['new_is_flat']):<9}")


if __name__ == '__main__':
    main()
