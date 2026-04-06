import sys; from pathlib import Path; import numpy as np
sys.path.insert(0, str(Path.cwd()))
from utils.metrics import brenner_gradient

data = np.load('data/real/sample_0000.npz')
images = data['images']
z_pos = data['z_positions']
print("Z        | Brenner ")
print("-------------------")
for i in range(len(images)):
    b = brenner_gradient(images[i])
    print(f"{z_pos[i]:7.1f} | {b:8.2f}")
