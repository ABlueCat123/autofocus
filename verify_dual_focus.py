"""
双层对焦字段可视化验证

对比:
  [现状] Z_flat = argmax(Brenner, no filter)
         Z_top  = argmax(SSV) in z_rel > 0
  [建议] Z_flat = argmax(Brenner, Gaussian sigma=2)
         Z_top  = last z in z_rel > 0 where local max sharpness > theta
"""
import sys
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from utils.metrics import brenner_gradient, sharpness_spatial_variance, local_sharpness_map


SAMPLES = [
    'sample_00004.npz',  # height 20
    'sample_00076.npz',  # height 100
    'sample_00001.npz',  # height 160
    'sample_00037.npz',  # height 180
    'sample_00003.npz',  # height 260
    'sample_00055.npz',  # height 340
]
DATA_DIR = Path(r'E:\newdata_npz_all')
OUT_DIR = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\figures_dual_verify')
OUT_DIR.mkdir(exist_ok=True)

GRID_SIZE = 8
LOCAL_THETA = 0.3  # proposed Z_top threshold: normalized local max sharpness


def compute_curves(images, z_positions):
    n = len(images)
    brenner_raw = np.array([brenner_gradient(img) for img in images])
    brenner_gauss = np.array([brenner_gradient(gaussian_filter(img, sigma=2.0)) for img in images])
    ssv = np.array([sharpness_spatial_variance(img, grid_size=GRID_SIZE) for img in images])
    local_max_sharp = np.zeros(n)
    for i, img in enumerate(images):
        smap = local_sharpness_map(img, GRID_SIZE)
        local_max_sharp[i] = smap.max()
    return brenner_raw, brenner_gauss, ssv, local_max_sharp


def current_dual(z_positions, brenner_raw, ssv):
    flat_idx = int(np.argmax(brenner_raw))
    z_flat = float(z_positions[flat_idx])
    above = z_positions > z_flat
    if above.any():
        ssv_m = np.where(above, ssv, -np.inf)
        top_idx = int(np.argmax(ssv_m))
    else:
        top_idx = flat_idx
    return flat_idx, top_idx


def proposed_dual(z_positions, brenner_gauss, local_max_sharp, theta=LOCAL_THETA):
    flat_idx = int(np.argmax(brenner_gauss))
    z_flat = float(z_positions[flat_idx])
    # normalize local max sharpness globally (so theta is comparable across samples)
    lm_norm = local_max_sharp / (local_max_sharp.max() + 1e-10)
    above = z_positions > z_flat
    valid = above & (lm_norm > theta)
    if valid.any():
        top_idx = int(np.where(valid)[0].max())  # LAST z satisfying condition
    else:
        top_idx = flat_idx
    return flat_idx, top_idx


def plot_sample(npz_path):
    d = np.load(npz_path)
    images = d['images']
    z = d['z_positions']  # already relative, focus at 0
    stored_flat_idx = int(d['focus_index'])
    stored_top_idx = int(d['focus_index_top'])
    is_flat = bool(d['is_flat'])
    ssv_stored = d['ssv_curve']
    brenner_stored = d['brenner_scores']

    br_raw, br_gauss, ssv, lm = compute_curves(images, z)
    cur_flat, cur_top = current_dual(z, br_raw, ssv)
    prop_flat, prop_top = proposed_dual(z, br_gauss, lm)

    # Normalize for plotting (different metrics, different scales)
    def norm(x): return x / (x.max() + 1e-10)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    ax = axes[0]
    ax.plot(z, norm(br_raw), 'o-', label='Brenner (raw)', color='tab:blue', alpha=0.7)
    ax.plot(z, norm(br_gauss), 's-', label='Brenner (Gaussian s=2)', color='tab:cyan', alpha=0.7)
    ax.plot(z, norm(ssv), '^-', label='SSV (grid=8)', color='tab:orange', alpha=0.9)
    ax.plot(z, norm(lm), 'v-', label=f'Local max sharpness (grid={GRID_SIZE})',
            color='tab:green', alpha=0.9)
    ax.axhline(LOCAL_THETA, ls=':', color='tab:green', alpha=0.5,
               label=f'local-max threshold θ={LOCAL_THETA}')

    # stored (matches current logic, re-confirm)
    ax.axvline(z[stored_flat_idx], ls='-', color='blue', lw=2, alpha=0.4,
               label=f'stored Z_flat = {z[stored_flat_idx]:.0f}')
    ax.axvline(z[stored_top_idx], ls='-', color='red', lw=2, alpha=0.4,
               label=f'stored Z_top = {z[stored_top_idx]:.0f}')

    # proposed
    ax.axvline(z[prop_flat], ls='--', color='blue', lw=2,
               label=f'proposed Z_flat = {z[prop_flat]:.0f}')
    ax.axvline(z[prop_top], ls='--', color='red', lw=2,
               label=f'proposed Z_top = {z[prop_top]:.0f}')

    ax.set_xlabel('z (relative, μm)')
    ax.set_ylabel('normalized metric')
    ax.set_title(f'{Path(npz_path).name}  |  is_flat={is_flat}  |  '
                 f'stored height_range={z[stored_top_idx]-z[stored_flat_idx]:.0f}μm')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    ax.grid(alpha=0.3)

    # image thumbnails at key z
    ax2 = axes[1]
    ax2.axis('off')
    picks = sorted(set([stored_flat_idx, stored_top_idx, prop_flat, prop_top,
                        0, len(z)-1, len(z)//2]))
    n_pick = len(picks)
    for k, idx in enumerate(picks):
        sub = fig.add_subplot(2, n_pick, n_pick + k + 1)
        sub.imshow(images[idx], cmap='gray', vmin=0, vmax=1)
        marks = []
        if idx == stored_flat_idx: marks.append('stored Zflat')
        if idx == stored_top_idx: marks.append('stored Ztop')
        if idx == prop_flat: marks.append('prop Zflat')
        if idx == prop_top: marks.append('prop Ztop')
        mark_str = '\n'.join(marks) if marks else ''
        sub.set_title(f'z={z[idx]:.0f}\n{mark_str}', fontsize=8)
        sub.axis('off')
    ax2.set_position([0, 0, 1, 0.02])  # hide placeholder

    plt.tight_layout()
    out_path = OUT_DIR / f'{Path(npz_path).stem}_verify.png'
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close()
    return {
        'name': Path(npz_path).name,
        'stored_Z_flat': z[stored_flat_idx],
        'stored_Z_top': z[stored_top_idx],
        'proposed_Z_flat': z[prop_flat],
        'proposed_Z_top': z[prop_top],
        'diff_top': z[prop_top] - z[stored_top_idx],
        'diff_flat': z[prop_flat] - z[stored_flat_idx],
    }


if __name__ == '__main__':
    print("Processing", len(SAMPLES), "dual-layer samples...")
    results = []
    for name in SAMPLES:
        p = DATA_DIR / name
        if not p.exists():
            print(f"SKIP (missing): {name}")
            continue
        r = plot_sample(p)
        results.append(r)
        print(f"  {r['name']}: stored(Zflat={r['stored_Z_flat']:.0f}, Ztop={r['stored_Z_top']:.0f}) "
              f"vs proposed(Zflat={r['proposed_Z_flat']:.0f}, Ztop={r['proposed_Z_top']:.0f})  "
              f"Δtop={r['diff_top']:+.0f}, Δflat={r['diff_flat']:+.0f}")

    # Summary table
    summary = OUT_DIR / 'summary.txt'
    with open(summary, 'w', encoding='utf-8') as f:
        f.write('name\tstored_Zflat\tstored_Ztop\tproposed_Zflat\tproposed_Ztop\tdiff_flat\tdiff_top\n')
        for r in results:
            f.write(f"{r['name']}\t{r['stored_Z_flat']:.0f}\t{r['stored_Z_top']:.0f}\t"
                    f"{r['proposed_Z_flat']:.0f}\t{r['proposed_Z_top']:.0f}\t"
                    f"{r['diff_flat']:+.0f}\t{r['diff_top']:+.0f}\n")
    print(f"\nSaved: {OUT_DIR}")
