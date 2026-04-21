"""
运行新数据训练 - 适配 E:\newdata_npz_all
"""
import subprocess
import sys

# 直接运行训练脚本
result = subprocess.run(
    [sys.executable, 'train_picl_simple.py'],
    capture_output=False,
    text=True
)

sys.exit(result.returncode)
