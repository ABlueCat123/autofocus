"""
Combined Z_top with is_flat check: if SSV max below threshold, return z_flat; else search.
"""
import sys
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')

import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, laplace
from utils.metrics import sharpness_spatial_variance, local_sharpness_map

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


def predict_ztop_combined(images, z_flat_idx, ssv_thresh=0.01, grid=8):
    """
    - Compute SSV curve on images above z_flat (smaller idx)
    - If max_ssv < ssv_thresh → flat, return z_flat
    - Else return argmax(ssv) in above region
    """
    ssv = np.array([sharpness_spatial_variance(img, grid_size=grid) for img in images])
    mask = np.arange(len(images)) < z_flat_idx
    if not mask.any():
        return z_flat_idx, False
    ssv_above_max = ssv[mask].max()
    is_flat = ssv_above_max < ssv_thresh
    if is_flat:
        return z_flat_idx, True
    ssv_m = np.where(mask, ssv, -np.inf)
    return int(np.argmax(ssv_m)), False


def main():
    dq = parse_dq(DQ_PATH)
    print("Loading images...")
    images_cache = {}
    for mc_i in range(32):
        sid = MC_TO_SAMPLE[mc_i]
        d = np.load(DATA_DIR / f'sample_{sid:05d}.npz')
        images_cache[sid] = d['images']

    for ssv_thresh in [0.005, 0.01, 0.02, 0.03, 0.05, 0.1]:
        errors = []
        preds = []
        flat_flags = []
        for i in range(32):
            imgs = images_cache[MC_TO_SAMPLE[i]]
            zf = predict_zflat(imgs)
            zt, is_f = predict_ztop_combined(imgs, zf, ssv_thresh=ssv_thresh)
            preds.append((zf, zt))
            flat_flags.append(is_f)
            errors.append(abs(zt - dq['z_top'][i]))
        arr = np.array(errors)
        n_flat = sum(flat_flags)
        # Count true duals in dq: those where z_flat - z_top >= 1
        true_dual = sum(1 for i in range(32) if dq['z_flat'][i] > dq['z_top'][i])
        print(f"ssv_thresh={ssv_thresh}: MAE={arr.mean():.2f}, ≤1={int((arr<=1).mean()*100)}%, "
              f"flat_predicted={n_flat}/32, true_dual_in_dq={true_dual}")

    # Best: use ssv_thresh=0.01
    print("\n== Detailed (ssv_thresh=0.01) ==")
    print(f"{'mc':<5}{'dq_flat':<8}{'dq_top':<8}{'dq_Δ':<6}{'pred_flat':<10}{'pred_top':<10}{'pred_is_flat':<13}{'|err_top|':<10}")
    for i in range(32):
        imgs = images_cache[MC_TO_SAMPLE[i]]
        zf = predict_zflat(imgs)
        zt, is_f = predict_ztop_combined(imgs, zf, ssv_thresh=0.01)
        err = abs(zt - dq['z_top'][i])
        dq_delta = dq['z_flat'][i] - dq['z_top'][i]
        mark = " *" if dq_delta > 0 else ""
        print(f"mc{i:<3}{dq['z_flat'][i]:<8}{dq['z_top'][i]:<8}{dq_delta:<6}{zf:<10}{zt:<10}{'flat' if is_f else 'dual':<13}{err:<10}{mark}")


if __name__ == '__main__':
    main()
