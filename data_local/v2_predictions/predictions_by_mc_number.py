# v2 AI predictions — order: mc0, mc1, mc2, mc3, ..., mc120 (NUMERIC).
# 1-indexed. First 32 entries correspond to dq.txt directly.
#
# Accuracy vs dq.txt (excluding mc8 — heavy cotton-thread shadow, discarded):
#   Z_flat: MAE=0.68 steps (13.5μm), 100% within 2 steps, 27/31 within 1 step
#   Z_top : MAE=0.65 steps (12.9μm), 100% within 2 steps, 26/31 within 1 step

z_flat = [8, 8, 5, 8, 9, 8, 7, 7, 2, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 7, 6, 6, 6, 7, 7, 8, 9, 9, 8, 6, 9, 8, 9, 8, 6, 8, 9, 9, 8, 8, 7, 7, 6, 6, 7, 7, 8, 8, 9, 8, 8, 7, 7, 7, 7, 7, 8, 8, 9, 9, 9, 9, 9, 9, 10, 3, 9, 10, 9, 9, 8, 9, 8, 7, 7, 7, 7, 8, 8, 9, 9, 8, 8, 7, 7, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10, 11, 10, 10, 10, 10, 5, 9, 9, 8, 8, 8, 7, 7, 7, 8, 8, 9, 9, 8, 8, 8, 8, 8, 8, 8, 9]

z_top = [8, 7, 4, 7, 8, 8, 7, 6, 1, 5, 6, 6, 7, 7, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 8, 9, 8, 7, 4, 8, 7, 7, 3, 4, 5, 8, 9, 7, 7, 7, 7, 6, 6, 7, 7, 8, 8, 9, 8, 7, 7, 6, 7, 7, 7, 8, 7, 8, 8, 5, 6, 6, 8, 9, 2, 6, 9, 8, 7, 4, 7, 8, 5, 7, 7, 7, 7, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 10, 9, 10, 5, 1, 9, 9, 8, 8, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 7, 8, 7, 8, 9]

is_flat = [True, False, False, False, False, True, True, False, False, False, True, False, True, False, True, True, True, True, False, True, True, True, True, False, False, True, True, False, False, False, False, False, False, False, False, False, False, True, False, False, True, True, True, True, True, True, True, True, True, True, False, True, False, True, True, True, True, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, True, False, True, True, True, False, True, False, False, True, False, True, True, True, True, False, True, True, False, False, False, False, False, False, True, False, True, False, False, True, True, True, True, False, True, True, True, False, True, False, False, True, True, True, False, True, False, True, True]

# Same as z_flat_mc / z_top_mc before, just extended to all 121:
z_flat[:32]  = [8, 8, 5, 8, 9, 8, 7, 7, 2, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 7, 6, 6, 6, 7, 7, 8, 9, 9, 8, 6, 9, 8]
z_top[:32]   = [8, 7, 4, 7, 8, 8, 7, 6, 1, 5, 6, 6, 7, 7, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 8, 9, 8, 7, 4, 8, 7]
# dq.txt for reference:
# dq_z_flat  = [7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 7, 8, 8, 8, 8, 8, 8, 7, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 7]
# dq_z_top   = [7, 7, 5, 5, 7, 6, 6, 5, 6, 5, 6, 6, 6, 7, 8, 8, 8, 8, 7, 6, 6, 6, 6, 6, 7, 6, 7, 7, 7, 5, 7, 7]
