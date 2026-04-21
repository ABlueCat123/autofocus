"""
Evaluate Z_flat algorithm candidates against dq.txt human annotations (mc0..mc31).

Candidates:
  A. Raw Brenner argmax (current)
  B. Gaussian-smoothed Brenner (sigma=2) argmax — the find_dual_focus_planes version
  C. Gaussian Brenner at different sigmas
  D. Laplacian variance
  E. Tenengrad
  F. Brenner on gaussian-smoothed image, weighted by central mass (ignore edges)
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


def laplacian_var(img):
    return float(np.var(laplace(img)))


def tenengrad(img):
    from scipy.ndimage import sobel
    gx = sobel(img, axis=1)
    gy = sobel(img, axis=0)
    return float(np.mean(gx*gx + gy*gy))


def brenner_on_gauss(img, sigma):
    return brenner_gradient(gaussian_filter(img, sigma=sigma))


def evaluate_candidate(name, score_fn, images_cache, dq):
    errors = []
    preds = []
    for mc_i in range(32):
        sid = MC_TO_SAMPLE[mc_i]
        imgs = images_cache[sid]
        scores = np.array([score_fn(img) for img in imgs])
        pred = int(np.argmax(scores))
        preds.append(pred)
        errors.append(abs(pred - dq['z_flat'][mc_i]))
    arr = np.array(errors)
    return {
        'name': name,
        'mae': arr.mean(),
        'rmse': np.sqrt((arr**2).mean()),
        'within_1': (arr <= 1).sum() / len(arr),
        'within_2': (arr <= 2).sum() / len(arr),
        'max_err': arr.max(),
        'preds': preds,
        'errors': errors,
    }


def main():
    dq = parse_dq(DQ_PATH)
    print("Loading images for mc0..mc31...")
    images_cache = {}
    for mc_i in range(32):
        sid = MC_TO_SAMPLE[mc_i]
        d = np.load(DATA_DIR / f'sample_{sid:05d}.npz')
        images_cache[sid] = d['images']
    print("Done.\n")

    candidates = [
        ('A: Raw Brenner', brenner_gradient),
        ('B: Gaussian Brenner σ=1', lambda im: brenner_on_gauss(im, 1.0)),
        ('C: Gaussian Brenner σ=2', lambda im: brenner_on_gauss(im, 2.0)),
        ('D: Gaussian Brenner σ=3', lambda im: brenner_on_gauss(im, 3.0)),
        ('E: Gaussian Brenner σ=5', lambda im: brenner_on_gauss(im, 5.0)),
        ('F: Laplacian variance', laplacian_var),
        ('G: Tenengrad', tenengrad),
        ('H: Lap var on Gauss σ=2', lambda im: laplacian_var(gaussian_filter(im, 2.0))),
    ]

    results = []
    for name, fn in candidates:
        r = evaluate_candidate(name, fn, images_cache, dq)
        results.append(r)
        print(f"{name:<35}  MAE={r['mae']:.2f}  RMSE={r['rmse']:.2f}  "
              f"≤1step={r['within_1']*100:.0f}%  ≤2step={r['within_2']*100:.0f}%  "
              f"max_err={r['max_err']}")

    # Find best and show per-sample prediction
    best = min(results, key=lambda r: r['mae'])
    print(f"\n== Best: {best['name']} ==")
    print(f"{'mc':<5}{'sample':<10}{'dq_flat':<10}{'pred':<8}{'|err|':<8}")
    print("-"*40)
    for i, mc_i in enumerate(range(32)):
        sid = MC_TO_SAMPLE[mc_i]
        print(f"mc{mc_i:<3} {sid:<10} {dq['z_flat'][mc_i]:<10} {best['preds'][i]:<8} {best['errors'][i]:<8}")


if __name__ == '__main__':
    main()
