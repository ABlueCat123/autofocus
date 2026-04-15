"""检查并删除损坏的NPZ文件"""
from pathlib import Path
import numpy as np

def check_and_clean():
    dirs = ['data/real', 'data/synthetic', 'data/merged']
    
    for data_dir in dirs:
        path = Path(data_dir)
        if not path.exists():
            continue
            
        files = sorted(path.glob('*.npz'))
        print(f"\n检查 {data_dir}: {len(files)} 个文件")
        
        bad_files = []
        for f in files:
            try:
                # 尝试加载文件
                d = np.load(f)
                # 检查必要字段
                if 'images' not in d or 'z_positions' not in d:
                    bad_files.append(f)
                    print(f"  ✗ {f.name}: 缺少必要字段")
            except Exception as e:
                bad_files.append(f)
                print(f"  ✗ {f.name}: {str(e)[:50]}")
        
        if not bad_files:
            print(f"  ✓ 所有文件正常")
        else:
            print(f"\n  发现 {len(bad_files)} 个损坏文件:")
            for f in bad_files:
                print(f"    - {f.name} ({f.stat().st_size/1024:.1f}KB)")
            
            # 询问是否删除
            resp = input(f"\n  是否删除这些文件? (y/n): ")
            if resp.lower() == 'y':
                for f in bad_files:
                    f.unlink()
                    print(f"    已删除: {f.name}")
                print(f"  剩余: {len(files) - len(bad_files)} 个文件")

if __name__ == "__main__":
    check_and_clean()
