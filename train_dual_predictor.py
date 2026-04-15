import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np

from models.dual_predictor import SingleShotDualPredictor
from utils.metrics import find_dual_focus_planes

class DualPlaneDataset(Dataset):
    def __init__(self, data_dir: str):
        """
        利用原生 Z-stack 数据（实时打标准确的双面临界点）构建面向单张推断的数据集
        """
        self.samples = [] # 元素: (image_tensor, dz_flat, dz_top)
        self.data_dir = Path(data_dir)
        
        # 遍历真实验证数据集提取绝对目标并相对化
        for npz_file in self.data_dir.glob('*.npz'):
            data = np.load(npz_file)
            images = data['images']
            z_pos = data['z_positions']
            
            # 使用带滤波修正的稳健双面提取器
            res = find_dual_focus_planes(images, z_pos, ssv_threshold=0.01)
            z_flat_true = res['z_flat']
            z_top_true = res['z_top'] if not res['is_flat'] else res['z_flat']
            
            for i in range(len(images)):
                img_array = images[i]
                current_z = z_pos[i]
                
                # 计算相对偏差：目标 - 当前。例如：如果当前深度是基底面，那么dz_flat=0
                dz_flat = z_flat_true - current_z
                dz_top  = z_top_true - current_z
                
                img_tensor = torch.from_numpy(img_array).unsqueeze(0).float() # (1, H, W)
                label_tensor = torch.tensor([dz_flat, dz_top], dtype=torch.float32)
                
                self.samples.append((img_tensor, label_tensor))
                
        print(f"数据加载完毕。从 {self.data_dir} 中成功构建 {len(self.samples)} 张离焦/合焦物理标定图像！")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def train_predictor():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 1. 挂载数据与模型
    data_dir = 'data/real'
    dataset = DualPlaneDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # 初始化模型，使用已有的 PI-CL 预训练权重
    model = SingleShotDualPredictor(encoder_checkpoint_path='checkpoints/picl_best.pth').to(device)
    
    # 2. 定义微观误差损失与优化器
    criterion = nn.L1Loss() # MAE直接等于物理微米偏差，非常适合调优评估
    optimizer = optim.Adam(model.regressor.parameters(), lr=1e-3, weight_decay=1e-4) # 仅训练 MLP 头
    
    # 3. 开始专注训练
    epochs = 200
    best_loss = float('inf')
    output_dir = Path('checkpoints')
    output_dir.mkdir(exist_ok=True)
    
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * imgs.size(0)
            
        epoch_loss /= len(dataloader.dataset)
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{epochs}] - MAE Loss: {epoch_loss:.2f} μm")
            
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), output_dir / 'dual_predictor_best.pth')
            
    print(f"训练完成！极值微观误差锁定在: {best_loss:.2f} μm，已保存到 {output_dir / 'dual_predictor_best.pth'}")

if __name__ == '__main__':
    train_predictor()
