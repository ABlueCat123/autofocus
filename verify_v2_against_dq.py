"""Compare v2 reprocess output against dq.txt."""
import numpy as np
from pathlib import Path

V2 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
DQ = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\dq.txt')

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


def main():
    dq = parse_dq(DQ)
    err_flat, err_top = [], []
    flat_flip_on_dual_dq = 0
    print(f"{'mc':<5}{'dq_flat':<8}{'dq_top':<8}{'v2_flat':<8}{'v2_top':<8}{'v2_is_flat':<12}"
          f"{'|Δflat|':<9}{'|Δtop|':<8}")
    print("-" * 72)
    for mc_i in range(32):
        sid = MC_TO_SAMPLE[mc_i]
        d = np.load(V2 / f'sample_{sid:05d}.npz')
        vf = int(d['focus_index'])
        vt = int(d['focus_index_top'])
        is_f = bool(d['is_flat'])
        df = abs(vf - dq['z_flat'][mc_i])
        dt = abs(vt - dq['z_top'][mc_i])
        err_flat.append(df); err_top.append(dt)
        mark = ""
        if dq['z_flat'][mc_i] > dq['z_top'][mc_i] and is_f:
            mark = " (dq_dual but v2_flat)"
        print(f"mc{mc_i:<3} {dq['z_flat'][mc_i]:<8}{dq['z_top'][mc_i]:<8}{vf:<8}{vt:<8}{str(is_f):<12}"
              f"{df:<9}{dt:<8}{mark}")
    af = np.array(err_flat); at = np.array(err_top)
    print("\n== Summary ==")
    print(f"Z_flat: MAE={af.mean():.2f}  ≤1step={(af<=1).sum()}/32  ≤2step={(af<=2).sum()}/32  max={af.max()}")
    print(f"Z_top:  MAE={at.mean():.2f}  ≤1step={(at<=1).sum()}/32  ≤2step={(at<=2).sum()}/32  max={at.max()}")
    print(f"\nFor comparison (from earlier eval of ORIGINAL E:\\newdata_npz_all):")
    print(f"  Z_flat original MAE=6.94, ≤1step=5/32")
    print(f"  Z_top  original MAE=4.97, ≤1step=? (around 15-20%)")


if __name__ == '__main__':
    main()
