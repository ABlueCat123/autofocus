import torch
import numpy as np
from pathlib import Path
from models.dual_predictor import SingleShotDualPredictor

def run_demo():
    print('=========== PI-CL Single-Shot Depth Estimation Demo ===========')
    pretrained_picl = 'checkpoints/picl_best.pth'
    predictor_weight = 'checkpoints/dual_predictor_best.pth'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[*] 加载单路预测中枢 ({device})...')
    model = SingleShotDualPredictor(encoder_checkpoint_path=pretrained_picl).to(device)
    
    state_dict = torch.load(predictor_weight, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    demo_file = 'data/real/sample_0000.npz'
    if not Path(demo_file).exists():
        return
        
    data = np.load(demo_file)
    images = data['images']
    z_pos = data['z_positions']
    
    Z_FLAT_REAL = -5455.71
    Z_TOP_REAL = -5435.71
    
    print(f'[*] 从 {demo_file} 进行随机盲测')
    print(f'   真实基底: {Z_FLAT_REAL} μm | 真实突起: {Z_TOP_REAL} μm\n')
    
    test_indices = [4, 12, 16]
    labels = ['深部纯失焦区域', '物理突起表面区域', '整体清晰贴壁基底']
    
    for i, idx in enumerate(test_indices):
        current_z = z_pos[idx]
        img_array = images[idx]
        
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0).float().to(device)
        
        with torch.no_grad():
            preds = model(img_tensor) # (1, 2)
            
        dz_flat_pred = preds[0, 0].item()
        dz_top_pred = preds[0, 1].item()
        
        predicted_z_flat = current_z + dz_flat_pred
        predicted_z_top = current_z + dz_top_pred
        
        print(f'>>> 场景 {i+1}: {labels[i]} (当前物理高度 Z={current_z:.2f} μm)')
        print(f'    预测推断突起厚度: {abs(predicted_z_top - predicted_z_flat):.4f} μm')
        print('-'*50)

if __name__ == '__main__':
    run_demo()
