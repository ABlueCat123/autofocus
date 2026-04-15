"""
删除每个mc文件夹中z=-7528.1的最后一张照片
"""
from pathlib import Path

def remove_last_z():
    source_dir = Path(r'E:\newdata')
    mc_folders = sorted([d for d in source_dir.iterdir() if d.is_dir() and d.name.startswith('mc')])
    
    print(f"找到 {len(mc_folders)} 个mc文件夹")
    print("开始删除每个文件夹中 z=-7528.1 的照片...")
    print("-" * 50)
    
    deleted = 0
    not_found = 0
    
    for folder in mc_folders:
        # 查找包含z-7528.1的PNG文件
        files_to_delete = list(folder.glob("*z-7528.1.png"))
        
        if files_to_delete:
            for f in files_to_delete:
                f.unlink()
                deleted += 1
                if deleted <= 5:
                    print(f"  已删除: {folder.name}/{f.name}")
        else:
            not_found += 1
            if not_found <= 3:
                print(f"  未找到z=-7528.1: {folder.name}")
    
    print("-" * 50)
    print(f"\n完成!")
    print(f"  已删除: {deleted} 个文件")
    print(f"  未找到: {not_found} 个文件夹")

if __name__ == '__main__':
    remove_last_z()
