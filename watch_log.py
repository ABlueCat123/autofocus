"""
实时查看训练日志
"""
import time
from pathlib import Path

log_file = Path(__file__).parent / 'train_picl_output.log'

print(f"监控训练日志: {log_file}\n")
print("=" * 70)

last_pos = 0
while True:
    try:
        if log_file.exists():
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                f.seek(last_pos)
                new_lines = f.read()
                if new_lines:
                    print(new_lines, end='', flush=True)
                    last_pos = f.tell()
        time.sleep(2)
    except KeyboardInterrupt:
        print("\n\n停止监控")
        break
    except Exception as e:
        print(f"\n错误: {e}")
        time.sleep(5)
