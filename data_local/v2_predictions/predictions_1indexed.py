# v2 AI inference results for all 121 samples (sample_00000 .. sample_00120)
# 1-indexed — image N in the 20-frame z-stack (N = 1..20).
# Smaller N = higher z (less negative absolute z).
# Order matches sample_id ascending (sample_00000, sample_00001, ..., sample_00120).

# -------- All 121 samples --------
z_flat = [8, 8, 6, 5, 9, 9, 8, 8, 8, 7, 7, 7, 8, 7, 8, 9, 9, 8, 8, 8, 8, 8, 8, 8, 7, 9, 8, 8, 8, 8, 8, 8, 7, 5, 6, 6, 6, 7, 7, 8, 9, 9, 8, 6, 8, 9, 8, 9, 8, 6, 8, 9, 9, 8, 8, 9, 7, 7, 6, 6, 7, 7, 8, 8, 9, 8, 8, 8, 7, 7, 7, 7, 7, 8, 8, 9, 9, 7, 9, 9, 9, 9, 10, 3, 9, 10, 9, 9, 7, 8, 9, 8, 7, 7, 7, 7, 8, 8, 9, 2, 9, 8, 8, 7, 7, 7, 7, 8, 8, 8, 6, 9, 9, 10, 10, 10, 11, 10, 10, 10, 10]

z_top = [8, 7, 6, 1, 9, 9, 8, 8, 7, 7, 7, 7, 7, 6, 8, 8, 8, 8, 8, 8, 7, 8, 7, 8, 7, 9, 7, 8, 8, 8, 8, 7, 7, 4, 6, 6, 6, 6, 5, 8, 9, 8, 7, 4, 7, 8, 7, 7, 3, 4, 5, 8, 9, 7, 7, 8, 7, 7, 6, 6, 7, 7, 8, 8, 9, 8, 8, 7, 7, 6, 7, 7, 7, 8, 7, 8, 8, 7, 5, 6, 6, 8, 9, 2, 6, 9, 8, 7, 6, 4, 7, 8, 5, 7, 7, 7, 7, 8, 8, 1, 8, 8, 7, 7, 7, 7, 7, 7, 8, 8, 5, 8, 8, 8, 9, 9, 9, 10, 9, 10, 5]

is_flat = [True, False, True, False, True, True, True, True, False, True, True, True, False, False, True, False, False, True, True, True, False, True, False, True, True, True, False, True, True, True, True, False, True, False, True, True, True, False, False, True, True, False, False, False, False, False, False, False, False, False, False, False, True, False, False, False, True, True, True, True, True, True, True, True, True, True, True, False, True, False, True, True, True, True, False, False, False, True, False, False, False, False, False, False, False, False, False, False, False, False, False, True, False, True, True, True, False, True, False, False, False, True, False, True, True, True, True, False, True, True, False, False, False, False, False, False, False, True, False, True, False]

# -------- mc0..mc31 only (order = mc0, mc1, mc2, ..., mc31) --------
# Directly comparable to dq.txt
z_flat_mc = [8, 8, 5, 8, 9, 8, 7, 7, 2, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 7, 6, 6, 6, 7, 7, 8, 9, 9, 8, 6, 9, 8]

z_top_mc = [8, 7, 4, 7, 8, 8, 7, 6, 1, 5, 6, 6, 7, 7, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 8, 9, 8, 7, 4, 8, 7]

# Human annotation from dq.txt:
dq_z_flat = [7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 7, 8, 8, 8, 8, 8, 8, 7, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 7]
dq_z_top  = [7, 7, 5, 5, 7, 6, 6, 5, 6, 5, 6, 6, 6, 7, 8, 8, 8, 8, 7, 6, 6, 6, 6, 6, 7, 6, 7, 7, 7, 5, 7, 7]

# v2 vs dq (1-indexed):
#   Z_flat MAE=0.78 steps, ≤1step=27/32
#   Z_top  MAE=0.78 steps, ≤1step=26/32
