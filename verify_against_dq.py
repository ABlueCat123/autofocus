"""
Compare stored (focus_index, focus_index_top) with human-annotated (z_flat, z_top) from dq.txt
for mc0..mc31 samples.
"""
import numpy as np
from pathlib import Path

DATA_DIR = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\newdata_npz_all')
DQ_PATH = Path(r'C:\Users\dengyu\Desktop\科研\autofocus\data_local\dq.txt')

# mc number -> sample_id
MC_TO_SAMPLE = {0:0,1:1,2:33,3:44,4:55,5:66,6:77,7:88,8:99,9:110,
                10:2,11:13,12:24,13:26,14:27,15:28,16:29,17:30,18:31,19:32,
                20:34,21:35,22:36,23:37,24:38,25:39,26:40,27:41,28:42,29:43,
                30:45,31:46}


def parse_dq(path):
    """Parse dq.txt which has two lines: z_top = [...], z_flat = [...]."""
    text = path.read_text()
    import re
    def grab(name):
        m = re.search(rf'{name}\s*=\s*\[([^\]]+)\]', text)
        return [int(x.strip()) for x in m.group(1).split(',')]
    return {'z_top': grab('z_top'), 'z_flat': grab('z_flat')}


def main():
    dq = parse_dq(DQ_PATH)
    print(f"dq.txt z_top:  {dq['z_top']}")
    print(f"dq.txt z_flat: {dq['z_flat']}")
    print()

    # Try both 0-indexed and 1-indexed interpretations
    print(f"{'mc':<5}{'sample':<10}{'stored_flat':<12}{'stored_top':<12}{'dq_flat':<10}{'dq_top':<10}{'|Δflat0|':<10}{'|Δflat1|':<10}{'|Δtop0|':<10}{'|Δtop1|':<10}")
    print("-" * 100)

    rows = []
    for mc_i in range(32):
        sid = MC_TO_SAMPLE[mc_i]
        d = np.load(DATA_DIR / f'sample_{sid:05d}.npz')
        stored_flat = int(d['focus_index'])
        stored_top = int(d['focus_index_top'])
        dq_flat = dq['z_flat'][mc_i]
        dq_top = dq['z_top'][mc_i]
        # 0-indexed: dq value is direct index. 1-indexed: dq value - 1
        dflat0 = abs(stored_flat - dq_flat)
        dflat1 = abs(stored_flat - (dq_flat - 1))
        dtop0 = abs(stored_top - dq_top)
        dtop1 = abs(stored_top - (dq_top - 1))
        rows.append((mc_i, sid, stored_flat, stored_top, dq_flat, dq_top, dflat0, dflat1, dtop0, dtop1))
        print(f"mc{mc_i:<3} {sid:<10} {stored_flat:<12} {stored_top:<12} {dq_flat:<10} {dq_top:<10} "
              f"{dflat0:<10} {dflat1:<10} {dtop0:<10} {dtop1:<10}")

    # Aggregate
    arr = np.array([[r[6], r[7], r[8], r[9]] for r in rows])
    print("\n== Aggregate |error| (steps = 20μm each) ==")
    print(f"  interpret dq as 0-indexed: mean|Δflat|={arr[:,0].mean():.2f}, mean|Δtop|={arr[:,2].mean():.2f}")
    print(f"  interpret dq as 1-indexed: mean|Δflat|={arr[:,1].mean():.2f}, mean|Δtop|={arr[:,3].mean():.2f}")


if __name__ == '__main__':
    main()
