import torch
import numpy as np
from PIL import Image
from pathlib import Path
import sys, re, os

sys.path.insert(0, str(Path(__file__).parent))
from models.dual_predictor import SingleShotDualPredictor

print('====== Single-Shot Dual-Plane Prediction ======')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SingleShotDualPredictor(encoder_checkpoint_path='checkpoints/picl_best.pth').to(device)
state_dict = torch.load('checkpoints/dual_predictor_best.pth', map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model.eval()

base_dir = Path('C:/Users/dengyu/Desktop/科研')
folders = ['mc', 'mc2', 'mc3', 'mc4', 'mc5']

# 之前通过完整Z-stack分析得到的每组真值
ground_truth = {
    'mc':  {'z_flat': -5455.71, 'z_top': -5435.71},
    'mc2': {'z_flat': -5546.95, 'z_top': -5536.95},
    'mc3': {'z_flat': -5515.50, 'z_top': -5505.50},
    'mc4': {'z_flat': -5508.20, 'z_top': -5478.20},
    'mc5': {'z_flat': -5455.71, 'z_top': -5435.71},
}

for folder_name in folders:
    folder = base_dir / folder_name
    if not folder.exists():
        continue
    
    # 收集所有 png
    png_files = sorted(folder.glob('*.png'), key=lambda p: int(re.search(r'idx(\d+)', p.name).group(1)))
    
    gt = ground_truth.get(folder_name, {})
    gt_flat = gt.get('z_flat', 0)
    gt_top = gt.get('z_top', 0)
    
    print(f'\n{"="*60}')
    print(f'  {folder_name} | 真值: Z_flat={gt_flat:.2f}, Z_top={gt_top:.2f}, 厚度={abs(gt_top-gt_flat):.1f} um')
    print(f'{"="*60}')
    
    # 每组只挑5张代表性的（均匀间隔）
    n = len(png_files)
    step = max(1, n // 5)
    samples = [png_files[i] for i in range(0, n, step)][:5]
    
    for png_path in samples:
        # 从文件名提取真实Z
        z_match = re.search(r'z(-?\d+\.?\d*)', png_path.stem)
        if z_match is None:
            continue
        current_z = float(z_match.group(1))
        idx_match = re.search(r'idx(\d+)', png_path.stem)
        idx = int(idx_match.group(1))
        
        # 加载并预处理
        img = Image.open(png_path)
        arr = np.array(img, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        if arr.max() > 0:
            arr = arr / arr.max()
        
        img_tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            preds = model(img_tensor)
        
        dz_flat = preds[0, 0].item()
        dz_top = preds[0, 1].item()
        z_flat_pred = current_z + dz_flat
        z_top_pred = current_z + dz_top
        thickness = abs(z_flat_pred - z_top_pred)
        
        err_flat = abs(z_flat_pred - gt_flat)
        err_top = abs(z_top_pred - gt_top)
        
        print(f'  idx{idx:2d} | 当前Z={current_z:9.2f} | '
              f'预测 Z_flat={z_flat_pred:9.2f} (误差{err_flat:5.1f}) | '
              f'预测 Z_top={z_top_pred:9.2f} (误差{err_top:5.1f}) | '
              f'厚度={thickness:5.1f}')
