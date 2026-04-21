"""Dump v2 predicted Z_flat / Z_top indices for all 121 samples + mc0..mc31 with dq comparison."""
import numpy as np
from pathlib import Path

V2 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
DQ = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\dq.txt')
OUT_ALL = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\v2_predictions.txt')
OUT_DQ = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\v2_predictions_mc0-31_vs_dq.txt')

MC_TO_SAMPLE = {0:0,1:1,2:33,3:44,4:55,5:66,6:77,7:88,8:99,9:110,
                10:2,11:13,12:24,13:26,14:27,15:28,16:29,17:30,18:31,19:32,
                20:34,21:35,22:36,23:37,24:38,25:39,26:40,27:41,28:42,29:43,
                30:45,31:46}

SAMPLE_TO_MC = {v:k for k,v in MC_TO_SAMPLE.items()}


def parse_dq(path):
    import re
    text = path.read_text()
    def grab(name):
        m = re.search(rf'{name}\s*=\s*\[([^\]]+)\]', text)
        return [int(x.strip()) for x in m.group(1).split(',')]
    return {'z_top': grab('z_top'), 'z_flat': grab('z_flat')}


dq = parse_dq(DQ)

# All 121 samples
with open(OUT_ALL, 'w', encoding='utf-8') as f:
    f.write('sample_id\tmc_name\tfocus_index(Z_flat)\tfocus_index_top(Z_top)\tis_flat\theight_range(μm)\tfocus_z_absolute\n')
    for sid in range(121):
        d = np.load(V2 / f'sample_{sid:05d}.npz')
        mc = f'mc{SAMPLE_TO_MC[sid]}' if sid in SAMPLE_TO_MC else '-'
        f.write(f'{sid:05d}\t{mc}\t{int(d["focus_index"])}\t{int(d["focus_index_top"])}\t'
                f'{bool(d["is_flat"])}\t{float(d["height_range"]):.0f}\t{float(d["focus_z_absolute"]):.1f}\n')

# mc0..mc31 with dq comparison
with open(OUT_DQ, 'w', encoding='utf-8') as f:
    f.write('mc\tsample_id\tv2_Z_flat\tv2_Z_top\tdq_Z_flat\tdq_Z_top\t|Δflat|\t|Δtop|\tv2_is_flat\n')
    errs_f, errs_t = [], []
    for mc_i in range(32):
        sid = MC_TO_SAMPLE[mc_i]
        d = np.load(V2 / f'sample_{sid:05d}.npz')
        vf = int(d['focus_index']); vt = int(d['focus_index_top'])
        df = dq['z_flat'][mc_i]; dt = dq['z_top'][mc_i]
        ef = abs(vf - df); et = abs(vt - dt)
        errs_f.append(ef); errs_t.append(et)
        f.write(f'mc{mc_i}\t{sid:05d}\t{vf}\t{vt}\t{df}\t{dt}\t{ef}\t{et}\t{bool(d["is_flat"])}\n')
    f.write(f'\n# Summary: Z_flat MAE={np.mean(errs_f):.2f} steps, Z_top MAE={np.mean(errs_t):.2f} steps\n')
    f.write(f'# Z_flat within 1 step: {sum(1 for e in errs_f if e<=1)}/32; '
            f'Z_top within 1 step: {sum(1 for e in errs_t if e<=1)}/32\n')

print(f'Saved: {OUT_ALL}')
print(f'Saved: {OUT_DQ}')
