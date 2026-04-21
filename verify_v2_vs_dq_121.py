"""Compare v2 predictions against updated dq.txt (all 121 samples)."""
import numpy as np
from pathlib import Path

V2 = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all_v2')
DQ = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\dq.txt')


def parse_dq(path):
    import re
    text = path.read_text()
    def grab(name):
        m = re.search(rf'{name}\s*=\s*\[([^\]]+)\]', text)
        return [int(x.strip()) for x in m.group(1).split(',')]
    return {'z_top': grab('z_top'), 'z_flat': grab('z_flat')}


# Build mc→sample mapping via lex sort
lex_sorted = sorted([f'mc{i}' for i in range(121)])
mc_to_sample = {int(n[2:]): sid for sid, n in enumerate(lex_sorted)}

# Load v2 predictions in numeric mc order (1-indexed)
z_flat_v2, z_top_v2, is_flat_v2 = [], [], []
for mc_i in range(121):
    sid = mc_to_sample[mc_i]
    d = np.load(V2 / f'sample_{sid:05d}.npz')
    z_flat_v2.append(int(d['focus_index']) + 1)
    z_top_v2.append(int(d['focus_index_top']) + 1)
    is_flat_v2.append(bool(d['is_flat']))

dq = parse_dq(DQ)
assert len(dq['z_flat']) == 121 and len(dq['z_top']) == 121, f"dq.txt has {len(dq['z_flat'])} entries, expected 121"

# Errors (absolute and signed)
ef_abs = [abs(z_flat_v2[i] - dq['z_flat'][i]) for i in range(121)]
et_abs = [abs(z_top_v2[i]  - dq['z_top'][i])  for i in range(121)]
ef_sgn = [z_flat_v2[i] - dq['z_flat'][i] for i in range(121)]
et_sgn = [z_top_v2[i]  - dq['z_top'][i]  for i in range(121)]

# dq-side dual/flat stats
dq_dual = [dq['z_flat'][i] > dq['z_top'][i] for i in range(121)]  # flat idx > top idx (larger idx = lower z)
# Note: z_flat > z_top (in 1-indexed, larger = lower z) means top is above flat, i.e., true dual.
# z_flat == z_top means flat sample.
dq_delta = [dq['z_flat'][i] - dq['z_top'][i] for i in range(121)]

def report(name, abs_err, sgn_err):
    a = np.array(abs_err); s = np.array(sgn_err)
    print(f"  {name}:")
    print(f"    MAE={a.mean():.3f} steps ({a.mean()*20:.1f}μm)")
    print(f"    exact:  {(a==0).sum()}/121 ({(a==0).mean()*100:.0f}%)")
    print(f"    ≤1step: {(a<=1).sum()}/121 ({(a<=1).mean()*100:.0f}%)")
    print(f"    ≤2step: {(a<=2).sum()}/121 ({(a<=2).mean()*100:.0f}%)")
    print(f"    ≤3step: {(a<=3).sum()}/121 ({(a<=3).mean()*100:.0f}%)")
    print(f"    max: {a.max()} steps")
    print(f"    signed bias: {s.mean():+.2f} steps (mean)")

print("="*55)
print("v2 AI vs dq.txt (121 samples, 1-indexed)")
print("="*55)
print("All 121 samples:")
report("Z_flat", ef_abs, ef_sgn)
print()
report("Z_top", et_abs, et_sgn)

# Exclude mc8 (cotton shadow)
mask31 = [i for i in range(121) if i != 8]
ef_ex = [ef_abs[i] for i in mask31]; et_ex = [et_abs[i] for i in mask31]
sf_ex = [ef_sgn[i] for i in mask31]; st_ex = [et_sgn[i] for i in mask31]
print("\nExcluding mc8 (120 samples, cotton-thread shadow):")
report("Z_flat", ef_ex, sf_ex)
print()
report("Z_top", et_ex, st_ex)

# dq dual-vs-flat breakdown
print("\n== dq.txt structure ==")
n_dual = sum(dq_dual); n_flat = 121 - n_dual
print(f"  dq flat (z_top == z_flat): {n_flat}/121")
print(f"  dq dual (z_top < z_flat): {n_dual}/121")
from collections import Counter
print(f"  dq height (z_flat - z_top) distribution: {dict(sorted(Counter(dq_delta).items()))}")

# v2 dual classification
n_v2_flat = sum(1 for x in is_flat_v2 if x)
print(f"  v2 flat: {n_v2_flat}/121, v2 dual: {121-n_v2_flat}/121")

# Worst outliers
print("\n== Worst outliers (|err|≥3) ==")
bad = [i for i in range(121) if ef_abs[i] >= 3 or et_abs[i] >= 3]
for i in bad:
    print(f"  mc{i}: v2=({z_flat_v2[i]},{z_top_v2[i]}) dq=({dq['z_flat'][i]},{dq['z_top'][i]}) "
          f"Δflat={ef_sgn[i]:+d} Δtop={et_sgn[i]:+d}")

# Error distribution histogram
print("\n== Error distribution ==")
print(f"  Z_flat signed: {dict(sorted(Counter(ef_sgn).items()))}")
print(f"  Z_top  signed: {dict(sorted(Counter(et_sgn).items()))}")

# Dual detection: where dq says dual, does v2 agree?
dq_true_dual = [i for i in range(121) if dq_dual[i]]
dq_true_flat = [i for i in range(121) if not dq_dual[i]]
v2_dual_on_dqdual = sum(1 for i in dq_true_dual if not is_flat_v2[i])
v2_dual_on_dqflat = sum(1 for i in dq_true_flat if not is_flat_v2[i])
print(f"\n== Dual-layer detection (is_flat flag) ==")
print(f"  TP (dq dual, v2 dual):  {v2_dual_on_dqdual}/{len(dq_true_dual)}")
print(f"  FN (dq dual, v2 flat):  {len(dq_true_dual) - v2_dual_on_dqdual}/{len(dq_true_dual)}")
print(f"  FP (dq flat, v2 dual):  {v2_dual_on_dqflat}/{len(dq_true_flat)}")
print(f"  TN (dq flat, v2 flat):  {len(dq_true_flat) - v2_dual_on_dqflat}/{len(dq_true_flat)}")
