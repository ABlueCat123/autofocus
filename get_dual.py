import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from utils.metrics import find_dual_focus_planes

abs_focus = [-5505.71, -5566.95, -5555.50, -5548.20]

for i, f in enumerate(sorted(Path('data/real').glob('*.npz'))):
    data = np.load(f)
    images, z_pos = data['images'], data['z_positions']
    res = find_dual_focus_planes(images, z_pos, ssv_threshold=0.01)
    
    z_f = res['z_flat'] + abs_focus[i]
    z_t = res['z_top'] + abs_focus[i]
    diff = res['z_top'] - res['z_flat']
    
    print(f"File {f.name}: Z_flat = {z_f:.2f}, Z_top = {z_t:.2f}, Difference = {diff:.2f} um")
