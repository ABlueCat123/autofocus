"""
Re-dump predictions in NUMERIC mc order (mc0, mc1, mc2, ..., mc120)
to match how humans would naturally read folder names.
"""
import numpy as np
from pathlib import Path

V2 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
OUT = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\v2_predictions')

# Full lex-sort → numeric mapping for all 121 mc folders
# Re-derive by simulating the lex sort of mc0..mc120
all_mc_numeric = list(range(121))
all_mc_names = [f'mc{i}' for i in all_mc_numeric]
lex_sorted = sorted(all_mc_names)  # same order as sample_id
# lex_order[i] is the mc number at sample_id i
lex_order = [int(name[2:]) for name in lex_sorted]
# mc_to_sample[mc_i] = sample_id for folder mcN
mc_to_sample = {mc_n: sid for sid, mc_n in enumerate(lex_order)}

# Now build arrays indexed by MC NUMBER (mc0..mc120)
z_flat_numeric = []
z_top_numeric = []
is_flat_numeric = []
for mc_n in range(121):
    sid = mc_to_sample[mc_n]
    d = np.load(V2 / f'sample_{sid:05d}.npz')
    z_flat_numeric.append(int(d['focus_index']) + 1)  # 1-indexed
    z_top_numeric.append(int(d['focus_index_top']) + 1)
    is_flat_numeric.append(bool(d['is_flat']))

with open(OUT / 'predictions_by_mc_number.py', 'w', encoding='utf-8') as f:
    f.write('# v2 AI predictions — order: mc0, mc1, mc2, mc3, ..., mc120 (NUMERIC).\n')
    f.write('# 1-indexed. First 32 entries correspond to dq.txt directly.\n\n')
    f.write(f'z_flat = {z_flat_numeric}\n\n')
    f.write(f'z_top = {z_top_numeric}\n\n')
    f.write(f'is_flat = {is_flat_numeric}\n\n')
    f.write('# Same as z_flat_mc / z_top_mc before, just extended to all 121:\n')
    f.write(f'z_flat[:32]  = {z_flat_numeric[:32]}\n')
    f.write(f'z_top[:32]   = {z_top_numeric[:32]}\n')
    f.write('# dq.txt for reference:\n')
    f.write('# dq_z_flat  = [7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 7, 8, 8, 8, 8, 8, 8, 7, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 7]\n')
    f.write('# dq_z_top   = [7, 7, 5, 5, 7, 6, 6, 5, 6, 5, 6, 6, 6, 7, 8, 8, 8, 8, 7, 6, 6, 6, 6, 6, 7, 6, 7, 7, 7, 5, 7, 7]\n')

print(f"z_flat (mc0..mc120 numeric order, first 32):")
print(f"  {z_flat_numeric[:32]}")
print(f"\nz_top (mc0..mc120 numeric order, first 32):")
print(f"  {z_top_numeric[:32]}")
print(f"\nSaved: {OUT / 'predictions_by_mc_number.py'}")
