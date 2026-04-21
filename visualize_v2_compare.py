"""
Visual comparison: v1 stored vs v2 picks on a few samples, with all curves.
"""
import sys
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

V1 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all')
V2 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
OUT = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\figures_v2_compare')
OUT.mkdir(exist_ok=True)

# Pick samples with biggest v1 errors from dq verification + a few v2 duals
MC_TO_SAMPLE = {0:0,1:1,2:33,3:44,4:55,23:37,24:38,29:43}
DQ_FLAT = {0:7,1:7,2:7,3:7,4:7,23:6,24:7,29:7}
DQ_TOP = {0:7,1:7,2:5,3:5,4:7,23:6,24:7,29:5}


def plot(mc_i, sid):
    d1 = np.load(V1 / f'sample_{sid:05d}.npz')
    d2 = np.load(V2 / f'sample_{sid:05d}.npz')

    z = d2['z_positions']  # v2 relative
    images = d2['images']

    # Curves
    brenner = d2['brenner_scores']
    lapvar = d2['lapvar_gauss2_curve']
    ssv = d2['ssv_curve']
    ssv_g = d2['ssv_gauss_curve']
    lm = d2['local_max_sharp_curve']

    v1_f = int(d1['focus_index'])
    v1_t = int(d1['focus_index_top'])
    v2_f = int(d2['focus_index'])
    v2_t = int(d2['focus_index_top'])

    dqf = DQ_FLAT[mc_i]
    dqt = DQ_TOP[mc_i]

    def norm(x): return x / (x.max() + 1e-10)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8),
                              gridspec_kw={'height_ratios': [2, 1]})

    ax = axes[0]
    # Plot curves with integer indices on x-axis for clarity
    xi = np.arange(len(images))
    ax.plot(xi, norm(brenner), 'o-', label='Brenner (raw, v1 Z_flat metric)',
            color='tab:blue', alpha=0.5)
    ax.plot(xi, norm(lapvar), 's-', label='LapVar-Gauss σ=2 (v2 Z_flat metric)',
            color='tab:cyan', lw=2)
    ax.plot(xi, norm(ssv), '^-', label='SSV (v1 Z_top metric)',
            color='tab:orange', alpha=0.5)
    ax.plot(xi, norm(ssv_g), 'v-', label='SSV-Gauss σ=1 (v2 Z_top metric)',
            color='tab:red', lw=2)
    ax.plot(xi, norm(lm), 'd-', label='local max sharp', color='tab:green', alpha=0.5)

    # Markers
    ax.axvline(v1_f, ls=':', color='blue', alpha=0.5, label=f'v1 Z_flat idx={v1_f}')
    ax.axvline(v1_t, ls=':', color='red', alpha=0.5, label=f'v1 Z_top idx={v1_t}')
    ax.axvline(v2_f, ls='--', color='blue', lw=2, label=f'v2 Z_flat idx={v2_f}')
    ax.axvline(v2_t, ls='--', color='red', lw=2, label=f'v2 Z_top idx={v2_t}')
    ax.axvline(dqf, ls='-', color='black', lw=2, alpha=0.6, label=f'dq Z_flat={dqf}')
    ax.axvline(dqt, ls='-', color='green', lw=2, alpha=0.6, label=f'dq Z_top={dqt}')

    ax.set_xlabel('image index (smaller = higher z)')
    ax.set_ylabel('normalized metric')
    ax.set_title(f'mc{mc_i} (sample_{sid:05d})  |  v2_is_flat={bool(d2["is_flat"])}  |  '
                 f'v2_height_range={float(d2["height_range"]):.0f}μm')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xticks(xi)

    # Thumbnails at key indices
    ax2 = axes[1]
    ax2.axis('off')
    picks = sorted(set([v1_f, v2_f, v1_t, v2_t, dqf, dqt]))
    n = len(picks)
    for k, idx in enumerate(picks):
        sub = fig.add_subplot(2, n, n + k + 1)
        sub.imshow(images[idx], cmap='gray', vmin=0, vmax=1)
        marks = []
        if idx == dqf: marks.append('dqFlat')
        if idx == dqt: marks.append('dqTop')
        if idx == v1_f: marks.append('v1F')
        if idx == v1_t: marks.append('v1T')
        if idx == v2_f: marks.append('v2F')
        if idx == v2_t: marks.append('v2T')
        sub.set_title(f'idx={idx}\n{"/".join(marks)}', fontsize=8)
        sub.axis('off')

    plt.tight_layout()
    plt.savefig(OUT / f'mc{mc_i}_sample{sid:05d}_v2compare.png', dpi=100, bbox_inches='tight')
    plt.close()


for mc_i, sid in MC_TO_SAMPLE.items():
    plot(mc_i, sid)
    print(f'  done: mc{mc_i}')

print(f'Saved to {OUT}')
