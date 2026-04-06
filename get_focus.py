import numpy as np
from pathlib import Path
for f in sorted(Path('data/real').glob('*.npz')):
    try:
        data = np.load(f, allow_pickle=True)
        # Note: In the npz files we saved focus_index 
        idx = int(data['focus_index'])
        print(f"File {f.name}: Focus Index = {idx}")
    except Exception as e:
        print(e)
