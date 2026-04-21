"""
Dump all 121 v2 predictions as 1-indexed Python lists (matching dq.txt convention).
Also re-verify against dq.txt assuming dq is 1-indexed.
"""
import numpy as np
from pathlib import Path

V2 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
DQ = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\dq.txt')
OUT = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\v2_predictions')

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


# ---- Build 1-indexed lists for all 121 samples (order = sample_00000 .. sample_00120) ----
z_flat_1idx = []
z_top_1idx = []
is_flat_list = []
for sid in range(121):
    d = np.load(V2 / f'sample_{sid:05d}.npz')
    z_flat_1idx.append(int(d['focus_index']) + 1)     # 0-based → 1-based
    z_top_1idx.append(int(d['focus_index_top']) + 1)
    is_flat_list.append(bool(d['is_flat']))

# ---- Also build 1-indexed lists for mc0..mc31 (order = mc0, mc1, mc2, ...) for dq comparison ----
z_flat_mc = []
z_top_mc = []
for mc_i in range(32):
    sid = MC_TO_SAMPLE[mc_i]
    d = np.load(V2 / f'sample_{sid:05d}.npz')
    z_flat_mc.append(int(d['focus_index']) + 1)
    z_top_mc.append(int(d['focus_index_top']) + 1)

# ---- Verify against dq (dq is 1-indexed per user) ----
dq = parse_dq(DQ)
errs_f = [abs(z_flat_mc[i] - dq['z_flat'][i]) for i in range(32)]
errs_t = [abs(z_top_mc[i] - dq['z_top'][i]) for i in range(32)]
print(f"== v2 vs dq.txt (both 1-indexed) ==")
print(f"Z_flat: MAE={np.mean(errs_f):.2f} steps,  ≤1step={sum(1 for e in errs_f if e<=1)}/32,  max={max(errs_f)}")
print(f"Z_top:  MAE={np.mean(errs_t):.2f} steps,  ≤1step={sum(1 for e in errs_t if e<=1)}/32,  max={max(errs_t)}")

# ---- Save as Python lists ----
out_py = OUT / 'predictions_1indexed.py'
with open(out_py, 'w', encoding='utf-8') as f:
    f.write('# v2 AI inference results for all 121 samples (sample_00000 .. sample_00120)\n')
    f.write('# 1-indexed — image N in the 20-frame z-stack (N = 1..20).\n')
    f.write('# Smaller N = higher z (less negative absolute z).\n')
    f.write('# Order matches sample_id ascending (sample_00000, sample_00001, ..., sample_00120).\n\n')

    f.write('# -------- All 121 samples --------\n')
    f.write(f'z_flat = {z_flat_1idx}\n\n')
    f.write(f'z_top = {z_top_1idx}\n\n')
    f.write(f'is_flat = {is_flat_list}\n\n')

    f.write('# -------- mc0..mc31 only (order = mc0, mc1, mc2, ..., mc31) --------\n')
    f.write('# Directly comparable to dq.txt\n')
    f.write(f'z_flat_mc = {z_flat_mc}\n\n')
    f.write(f'z_top_mc = {z_top_mc}\n\n')
    f.write('# Human annotation from dq.txt:\n')
    f.write(f'dq_z_flat = {dq["z_flat"]}\n')
    f.write(f'dq_z_top  = {dq["z_top"]}\n\n')
    f.write(f'# v2 vs dq (1-indexed):\n')
    f.write(f'#   Z_flat MAE={np.mean(errs_f):.2f} steps, ≤1step={sum(1 for e in errs_f if e<=1)}/32\n')
    f.write(f'#   Z_top  MAE={np.mean(errs_t):.2f} steps, ≤1step={sum(1 for e in errs_t if e<=1)}/32\n')

# Also save plain lists in txt (dq.txt-like format)
out_txt = OUT / 'predictions_1indexed.txt'
with open(out_txt, 'w', encoding='utf-8') as f:
    f.write('# v2 AI predictions, 1-indexed, order = sample_00000 .. sample_00120\n\n')
    f.write(f'z_flat = {z_flat_1idx}\n')
    f.write(f'z_top = {z_top_1idx}\n\n')
    f.write('# mc0..mc31 subset (order = mc0, mc1, ..., mc31) for direct dq comparison\n')
    f.write(f'z_flat_mc = {z_flat_mc}\n')
    f.write(f'z_top_mc = {z_top_mc}\n')

print(f"\nSaved:")
print(f"  {out_py}")
print(f"  {out_txt}")
