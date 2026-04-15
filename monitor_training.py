"""
训练进度监控脚本
实时显示PI-CL和RL训练进度
"""
import time
import os
from pathlib import Path
from datetime import datetime


def check_training_progress():
    """检查训练进度"""
    log_dir = Path(__file__).parent / 'logs'
    ckpt_dir = Path(__file__).parent / 'checkpoints'
    
    print("=" * 70)
    print(f"训练进度监控 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 检查PI-CL训练日志
    picl_log = log_dir / 'picl'
    if picl_log.exists():
        tfevents = sorted(picl_log.glob("events.out.tfevents.*"))
        if tfevents:
            latest = tfevents[-1]
            age = time.time() - latest.stat().st_mtime
            print(f"\n✓ PI-CL TensorBoard日志: {latest.name}")
            print(f"  最后更新: {age:.0f}秒前")
    
    # 检查RL训练日志
    rl_log = log_dir / 'dual_rl'
    if rl_log.exists():
        tfevents = sorted(rl_log.glob("events.out.tfevents.*"))
        if tfevents:
            latest = tfevents[-1]
            age = time.time() - latest.stat().st_mtime
            print(f"\n✓ RL TensorBoard日志: {latest.name}")
            print(f"  最后更新: {age:.0f}秒前")
    
    # 检查检查点文件
    print(f"\n检查点文件:")
    ckpt_files = sorted(ckpt_dir.glob("*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
    for ckpt in ckpt_files[:5]:
        age = time.time() - ckpt.stat().st_mtime
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        print(f"  {ckpt.name:30s} {size_mb:6.1f}MB  ({age:.0f}秒前)")
    
    # 检查数据文件数量
    real_data = Path(__file__).parent / 'data' / 'real'
    if real_data.exists():
        n_real = len(list(real_data.glob("*.npz")))
        print(f"\n真实数据文件: {n_real} 个")
    
    synthetic_data = Path(__file__).parent / 'data' / 'synthetic'
    if synthetic_data.exists():
        n_synth = len(list(synthetic_data.glob("*.npz")))
        print(f"合成数据文件: {n_synth} 个")
    
    # 检查进程
    import subprocess
    try:
        result = subprocess.run(
            ['tasklist', '/FI', 'IMAGENAME eq python.exe'],
            capture_output=True, text=True, encoding='gbk'
        )
        lines = [l for l in result.stdout.split('\n') if 'python.exe' in l and 'train' in l.lower()]
        if lines:
            print(f"\n活跃训练进程:")
            for line in lines[:3]:
                print(f"  {line.strip()}")
    except:
        pass
    
    print("\n" + "=" * 70)


def watch_loop(interval=10):
    """循环监控"""
    print(f"开始监控训练进度 (每{interval}秒刷新, Ctrl+C停止)...\n")
    try:
        while True:
            check_training_progress()
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n\n监控已停止")


if __name__ == "__main__":
    import sys
    if '--watch' in sys.argv:
        watch_loop(10)
    else:
        check_training_progress()
