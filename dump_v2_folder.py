"""Dump v2 predictions into a folder: one summary.txt + one file per sample."""
import numpy as np
from pathlib import Path

V2 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
DQ = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\dq.txt')
OUT = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\v2_predictions')
OUT.mkdir(exist_ok=True)
PER = OUT / 'per_sample'
PER.mkdir(exist_ok=True)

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

# ---- Master summary ----
with open(OUT / 'summary.txt', 'w', encoding='utf-8') as f:
    f.write('# v2 AI inference results — all 121 samples\n')
    f.write('# Algorithm: Z_flat = argmax(LapVar(GaussianBlur(img, σ=2)))\n')
    f.write('#            Z_top  = argmax(SSV(GaussianBlur(img, σ=1))) in window [Z_flat-5, Z_flat-1]\n')
    f.write('# Field meaning:\n')
    f.write('#   focus_index: image index (0-19) of Z_flat. Smaller index = higher z (less negative).\n')
    f.write('#   focus_index_top: image index of Z_top (tissue peak).\n')
    f.write('#   is_flat: True if sample considered single-layer (SSV peak < 0.02).\n')
    f.write('#   height_range: z_top - z_flat in μm (relative, step=20μm).\n')
    f.write('#   focus_z_absolute: absolute z (μm) of Z_flat plane.\n')
    f.write('#   z_top_absolute: absolute z (μm) of Z_top plane.\n')
    f.write('#   dq_flat/dq_top: human-annotated index (only for mc0-mc31).\n\n')
    f.write('sample_id\tmc\tfocus_index\tfocus_index_top\tis_flat\theight_range_um\tfocus_z_abs\tz_top_abs\tdq_flat\tdq_top\n')
    for sid in range(121):
        d = np.load(V2 / f'sample_{sid:05d}.npz')
        mc_i = SAMPLE_TO_MC.get(sid)
        mc = f'mc{mc_i}' if mc_i is not None else '-'
        z_rel = d['z_positions']
        fi = int(d['focus_index']); ti = int(d['focus_index_top'])
        fz_abs = float(d['focus_z_absolute'])
        tz_abs = fz_abs + float(z_rel[ti])
        dqf = dq['z_flat'][mc_i] if mc_i is not None and mc_i < 32 else '-'
        dqt = dq['z_top'][mc_i]  if mc_i is not None and mc_i < 32 else '-'
        f.write(f'{sid:05d}\t{mc}\t{fi}\t{ti}\t{bool(d["is_flat"])}\t{float(d["height_range"]):.0f}\t'
                f'{fz_abs:.1f}\t{tz_abs:.1f}\t{dqf}\t{dqt}\n')

    # aggregate stats
    n_flat = n_dual = 0
    for sid in range(121):
        d = np.load(V2 / f'sample_{sid:05d}.npz')
        if bool(d['is_flat']): n_flat += 1
        else: n_dual += 1
    f.write(f'\n# Total: {n_flat} flat, {n_dual} dual\n')

# ---- Per-sample files ----
for sid in range(121):
    d = np.load(V2 / f'sample_{sid:05d}.npz')
    z_rel = d['z_positions']
    fi = int(d['focus_index']); ti = int(d['focus_index_top'])
    fz_abs = float(d['focus_z_absolute'])
    tz_abs = fz_abs + float(z_rel[ti])
    mc_i = SAMPLE_TO_MC.get(sid)
    mc = f'mc{mc_i}' if mc_i is not None else '(no mc label)'

    lines = []
    lines.append(f'# sample_{sid:05d}  ({mc})')
    lines.append(f'# v2 model inference result')
    lines.append('')
    lines.append(f'Z_flat:')
    lines.append(f'  image_index    : {fi}  (of 0..19)')
    lines.append(f'  z_relative     : {float(z_rel[fi]):.1f} μm')
    lines.append(f'  z_absolute     : {fz_abs:.1f} μm')
    lines.append('')
    lines.append(f'Z_top:')
    lines.append(f'  image_index    : {ti}')
    lines.append(f'  z_relative     : {float(z_rel[ti]):.1f} μm')
    lines.append(f'  z_absolute     : {tz_abs:.1f} μm')
    lines.append('')
    lines.append(f'is_flat        : {bool(d["is_flat"])}')
    lines.append(f'height_range   : {float(d["height_range"]):.1f} μm')
    lines.append(f'ssv_peak       : {float(d["ssv_peak"]):.4f}')
    if mc_i is not None and mc_i < 32:
        lines.append('')
        lines.append(f'# Human annotation (dq.txt):')
        lines.append(f'dq_Z_flat      : {dq["z_flat"][mc_i]}')
        lines.append(f'dq_Z_top       : {dq["z_top"][mc_i]}')
        lines.append(f'|Δflat|        : {abs(fi - dq["z_flat"][mc_i])}')
        lines.append(f'|Δtop|         : {abs(ti - dq["z_top"][mc_i])}')
    lines.append('')
    lines.append(f'# 20-frame z stack (z_relative, μm):')
    z_marks = []
    for i in range(20):
        mark = ''
        if i == fi and i == ti: mark = '  ← Z_flat = Z_top'
        elif i == fi: mark = '  ← Z_flat'
        elif i == ti: mark = '  ← Z_top'
        z_marks.append(f'  idx{i:2d}  z_rel={float(z_rel[i]):+7.1f}μm  z_abs={fz_abs + float(z_rel[i]):.1f}μm{mark}')
    lines.extend(z_marks)

    (PER / f'sample_{sid:05d}.txt').write_text('\n'.join(lines), encoding='utf-8')

print(f'Written to {OUT}')
print(f'  summary.txt: 121 rows master table')
print(f'  per_sample/: 121 per-sample detail files')
