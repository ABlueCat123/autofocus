"""
Z_top search constrained to small window above z_flat (human annotations show max 2-step diff).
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


def predict_ztop_windowed(images, z_flat, window=3, ssv_thresh=0.02, grid=8):
    """
    Search SSV argmax in window [z_flat - window, z_flat - 1].
    If max SSV in that window < threshold → flat, return z_flat.
    """
    lo = max(0, z_flat - window)
    hi = z_flat  # exclusive upper bound
    if lo >= hi:
        return z_flat, True
    ssv = np.array([sharpness_spatial_variance(images[i], grid_size=grid)
                    for i in range(lo, hi)])
    if ssv.max() < ssv_thresh:
        return z_flat, True
    return int(lo + np.argmax(ssv)), False


def main():
    dq = parse_dq(DQ_PATH)
    print("Loading images...")
    images_cache = {}
    for i in range(32):
        sid = MC_TO_SAMPLE[i]
        d = np.load(DATA_DIR / f'sample_{sid:05d}.npz')
        images_cache[sid] = d['images']

    print(f"{'window':<8} {'thresh':<8} {'MAE':<6} {'≤1':<5} {'≤2':<5} {'n_flat':<8} {'TP_dual':<8} {'FP_dual':<8}")
    for window in [1, 2, 3, 5]:
        for thr in [0.005, 0.01, 0.02, 0.03, 0.05]:
            errors = []
            tp = fp = 0
            n_flat = 0
            for i in range(32):
                imgs = images_cache[MC_TO_SAMPLE[i]]
                zf = predict_zflat(imgs)
                zt, is_f = predict_ztop_windowed(imgs, zf, window=window, ssv_thresh=thr)
                errors.append(abs(zt - dq['z_top'][i]))
                true_dual = dq['z_flat'][i] > dq['z_top'][i]
                if is_f:
                    n_flat += 1
                if (not is_f) and true_dual:
                    tp += 1
                if (not is_f) and (not true_dual):
                    fp += 1
            arr = np.array(errors)
            print(f"{window:<8} {thr:<8} {arr.mean():<6.2f} "
                  f"{(arr<=1).sum()}/{32:<3} {(arr<=2).sum()}/{32:<3} "
                  f"{n_flat:<8} {tp}/12{'   ':<5} {fp}/20")


if __name__ == '__main__':
    main()
