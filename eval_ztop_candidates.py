"""
Evaluate Z_top algorithm candidates against dq.txt.
Z_top prediction uses the best Z_flat predictor (H: LapVar on Gauss σ=2) as anchor.

Candidates for Z_top:
  T1. SSV argmax above z_flat (current)
  T2. Last z above z_flat with normalized local-max-sharpness > θ
  T3. Last z above z_flat with normalized local-max-sharpness > θ, on Gaussian-filtered image
  T4. Local-max-sharpness argmax above z_flat
  T5. Ignore above constraint, use SSV argmax globally
"""
import sys
sys.path.insert(0, r'C:\Users\dengyu\Desktop\科研\autofocus')

import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, laplace
from utils.metrics import brenner_gradient, sharpness_spatial_variance, local_sharpness_map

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
    scores = np.array([laplacian_var_gauss2(img) for img in images])
    return int(np.argmax(scores))


# ---------- Z_top candidates ----------
# NOTE: image index 0 is at the LARGEST z (least negative). "Above z_flat" in physical
# sense (smaller absolute z = deeper into sample from +side OR physically higher,
# depending on convention) corresponds to SMALLER image index than z_flat.
# DQ observation: z_top <= z_flat typically, confirming "smaller index = above".

def t1_ssv_argmax_above(images, z_flat_idx):
    ssv = np.array([sharpness_spatial_variance(img, grid_size=8) for img in images])
    mask = np.arange(len(images)) < z_flat_idx  # smaller index = above
    if not mask.any():
        return z_flat_idx
    ssv_m = np.where(mask, ssv, -np.inf)
    return int(np.argmax(ssv_m))


def t2_last_local_sharp_above(images, z_flat_idx, theta=0.3):
    lm = np.array([local_sharpness_map(img, 8).max() for img in images])
    lm_norm = lm / (lm.max() + 1e-10)
    # "Last" above z_flat means SMALLEST index where condition holds
    # (because going from z_flat toward smaller idx = going higher;
    # the HIGHEST z-plane still sharp = smallest index satisfying condition)
    indices = np.arange(len(images))
    valid = (indices < z_flat_idx) & (lm_norm > theta)
    if not valid.any():
        return z_flat_idx
    return int(indices[valid].min())


def t3_last_local_sharp_above_gauss(images, z_flat_idx, theta=0.3):
    gauss = [gaussian_filter(img, sigma=2.0) for img in images]
    lm = np.array([local_sharpness_map(img, 8).max() for img in gauss])
    lm_norm = lm / (lm.max() + 1e-10)
    indices = np.arange(len(images))
    valid = (indices < z_flat_idx) & (lm_norm > theta)
    if not valid.any():
        return z_flat_idx
    return int(indices[valid].min())


def t4_local_sharp_argmax_above(images, z_flat_idx):
    lm = np.array([local_sharpness_map(img, 8).max() for img in images])
    mask = np.arange(len(images)) < z_flat_idx
    if not mask.any():
        return z_flat_idx
    lm_m = np.where(mask, lm, -np.inf)
    return int(np.argmax(lm_m))


def t5_ssv_argmax_global(images, z_flat_idx):
    ssv = np.array([sharpness_spatial_variance(img, grid_size=8) for img in images])
    return int(np.argmax(ssv))


def t6_nearest_above(images, z_flat_idx):
    """z_top = z_flat - 1 (always one step above). Dummy baseline."""
    return max(0, z_flat_idx - 1)


def t7_equal_zflat(images, z_flat_idx):
    """z_top = z_flat (assume flat). Dummy baseline."""
    return z_flat_idx


def t8_last_local_sharp_above_th05(images, z_flat_idx):
    return t2_last_local_sharp_above(images, z_flat_idx, theta=0.5)


def t9_last_local_sharp_above_th02(images, z_flat_idx):
    return t2_last_local_sharp_above(images, z_flat_idx, theta=0.2)


def evaluate(name, fn, images_cache, dq, zflat_preds):
    errors = []
    preds = []
    for i, mc_i in enumerate(range(32)):
        sid = MC_TO_SAMPLE[mc_i]
        imgs = images_cache[sid]
        pred = fn(imgs, zflat_preds[i])
        preds.append(pred)
        errors.append(abs(pred - dq['z_top'][mc_i]))
    arr = np.array(errors)
    return {
        'name': name,
        'mae': arr.mean(),
        'within_1': (arr <= 1).sum() / len(arr),
        'within_2': (arr <= 2).sum() / len(arr),
        'max_err': arr.max(),
        'preds': preds, 'errors': errors,
    }


def main():
    dq = parse_dq(DQ_PATH)
    print("Loading images...")
    images_cache = {}
    for mc_i in range(32):
        sid = MC_TO_SAMPLE[mc_i]
        d = np.load(DATA_DIR / f'sample_{sid:05d}.npz')
        images_cache[sid] = d['images']

    # Pre-compute z_flat using best method
    zflat_preds = [predict_zflat(images_cache[MC_TO_SAMPLE[i]]) for i in range(32)]
    zflat_errors = [abs(zflat_preds[i] - dq['z_flat'][i]) for i in range(32)]
    print(f"Z_flat via LapVar-Gauss2: MAE={np.mean(zflat_errors):.2f}, "
          f"≤1step={sum(1 for e in zflat_errors if e<=1)/32*100:.0f}%\n")

    cands = [
        ('T1: SSV argmax above', t1_ssv_argmax_above),
        ('T2: last local-sharp above (θ=0.3)', t2_last_local_sharp_above),
        ('T3: last local-sharp above Gauss (θ=0.3)', t3_last_local_sharp_above_gauss),
        ('T4: local-sharp argmax above', t4_local_sharp_argmax_above),
        ('T5: SSV argmax global (no above)', t5_ssv_argmax_global),
        ('T6: z_flat - 1 (dummy)', t6_nearest_above),
        ('T7: z_top = z_flat (dummy flat)', t7_equal_zflat),
        ('T8: last local-sharp above (θ=0.5)', t8_last_local_sharp_above_th05),
        ('T9: last local-sharp above (θ=0.2)', t9_last_local_sharp_above_th02),
    ]

    print(f"{'Candidate':<45} {'MAE':<7} {'≤1':<7} {'≤2':<7} {'max':<5}")
    print("-"*75)
    results = []
    for name, fn in cands:
        r = evaluate(name, fn, images_cache, dq, zflat_preds)
        results.append(r)
        print(f"{name:<45} {r['mae']:<7.2f} {r['within_1']*100:<6.0f}% {r['within_2']*100:<6.0f}% {r['max_err']:<5}")

    best = min(results, key=lambda r: r['mae'])
    print(f"\n== Best Z_top: {best['name']} ==")
    print(f"{'mc':<5}{'dq_flat':<8}{'dq_top':<8}{'pred_flat':<10}{'pred_top':<10}{'|err_top|':<10}")
    for i in range(32):
        print(f"mc{i:<3} {dq['z_flat'][i]:<8} {dq['z_top'][i]:<8} "
              f"{zflat_preds[i]:<10} {best['preds'][i]:<10} {best['errors'][i]:<10}")


if __name__ == '__main__':
    main()
