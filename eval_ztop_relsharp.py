"""
Test Z_top via relative local-sharpness threshold:
Z_top = highest z (smallest idx) above z_flat where local-max-sharpness ≥ θ · lm[z_flat]
"""
import sys
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')

import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, laplace
from utils.metrics import local_sharpness_map

DATA_DIR = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all')
DQ_PATH = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\dq.txt')
MC_TO_SAMPLE = {0:0,1:1,2:33,3:44,4:55,5:66,6:77,7:88,8:99,9:110,
                10:2,11:13,12:24,13:26,14:27,15:28,16:29,17:30,18:31,19:32,
                20:34,21:35,22:36,23:37,24:38,25:39,26:40,27:41,28:42,29:43,
                30:45,31:46}


def parse_dq(path):
    import re
    text = path.read_text()
    def grab(name):
        m = re.search(rf'{name}\s*=\s*\[([^\]]+)\]', text)
        return [int(x.strip()) for x in m.group(1).split(',')]
    return {'z_top': grab('z_top'), 'z_flat': grab('z_flat')}


def laplacian_var_gauss2(img):
    return float(np.var(laplace(gaussian_filter(img, sigma=2.0))))


def predict_zflat(images):
    return int(np.argmax([laplacian_var_gauss2(img) for img in images]))


def predict_ztop_relsharp(images, z_flat_idx, rel_theta=0.4, grid=8):
    """
    Highest z (smallest idx) above z_flat where local-max-sharpness ≥ rel_theta · lm[z_flat].
    If no candidate above z_flat satisfies condition → return z_flat (flat sample).
    """
    lm = np.array([local_sharpness_map(img, grid_size=grid).max() for img in images])
    if z_flat_idx == 0:
        return z_flat_idx
    lm_flat = lm[z_flat_idx]
    threshold = rel_theta * lm_flat
    above_idx = np.arange(z_flat_idx)  # 0..z_flat_idx-1
    valid = lm[above_idx] >= threshold
    if not valid.any():
        return z_flat_idx
    return int(above_idx[valid].min())


def main():
    dq = parse_dq(DQ_PATH)
    print("Loading images...")
    images_cache = {}
    for i in range(32):
        sid = MC_TO_SAMPLE[i]
        d = np.load(DATA_DIR / f'sample_{sid:05d}.npz')
        images_cache[sid] = d['images']

    # Pre-compute z_flat
    zflat_preds = [predict_zflat(images_cache[MC_TO_SAMPLE[i]]) for i in range(32)]

    print(f"\n{'θ':<6} {'MAE':<6} {'≤1':<7} {'≤2':<7} {'TP_dual':<9} {'FP_dual':<9} {'n_flat':<8}")
    for rel_theta in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        errors = []
        tp = fp = 0
        n_flat = 0
        for i in range(32):
            imgs = images_cache[MC_TO_SAMPLE[i]]
            zf = zflat_preds[i]
            zt = predict_ztop_relsharp(imgs, zf, rel_theta=rel_theta)
            is_flat_pred = (zt == zf)
            true_dual = dq['z_flat'][i] > dq['z_top'][i]
            if is_flat_pred:
                n_flat += 1
            if (not is_flat_pred) and true_dual:
                tp += 1
            if (not is_flat_pred) and (not true_dual):
                fp += 1
            errors.append(abs(zt - dq['z_top'][i]))
        arr = np.array(errors)
        print(f"{rel_theta:<6} {arr.mean():<6.2f} {(arr<=1).sum()}/32  {(arr<=2).sum()}/32  "
              f"{tp}/12{'     ':<5} {fp}/20{'     ':<5} {n_flat}/32")

    print("\n== Per-sample at best θ (0.5) ==")
    print(f"{'mc':<5}{'dqΔ':<6}{'pred_flat':<10}{'pred_top':<10}{'dq_top':<8}{'err':<5}")
    best_theta = 0.5
    for i in range(32):
        imgs = images_cache[MC_TO_SAMPLE[i]]
        zf = zflat_preds[i]
        zt = predict_ztop_relsharp(imgs, zf, rel_theta=best_theta)
        dq_delta = dq['z_flat'][i] - dq['z_top'][i]
        err = abs(zt - dq['z_top'][i])
        mark = '*' if dq_delta > 0 else ''
        print(f"mc{i:<3}{dq_delta:<6}{zf:<10}{zt:<10}{dq['z_top'][i]:<8}{err:<5}{mark}")


if __name__ == '__main__':
    main()
