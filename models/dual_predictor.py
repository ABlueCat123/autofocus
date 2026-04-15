import torch
import torch.nn as nn
from models.encoder import PICLEncoder

class SingleShotDualPredictor(nn.Module):
    """
    单发双面深度预测器（Single-Shot Dual-Plane Predictor）
    基于冻结参数的物理信息对比学习编码器（PI-CL Encoder），直接对单张输入的显微图像进行双目标深度回归预测。
    输出：[dz_flat, dz_top] （表示当前图像与基底层、突起面的Z轴距离偏离值，单位为相对Z刻度或μm）
    """
    def __init__(self, encoder_checkpoint_path: str = None, feature_dim: int = 512, hidden_dim: int = 128):
        super().__init__()
        
        # 1. 初始化基础编码器
        self.encoder = PICLEncoder(backbone='resnet18', feature_dim=feature_dim, pretrained=False)
        
        # 2. 挂载已有的权重
        if encoder_checkpoint_path:
            # 加载特征提取器主干权重
            ckpt = torch.load(encoder_checkpoint_path, map_location='cpu', weights_only=False)
            # 支持两种格式: 完整checkpoint dict 或 纯state_dict
            if 'encoder_state_dict' in ckpt:
                state_dict = ckpt['encoder_state_dict']
            else:
                state_dict = ckpt
            # 兼容带有 "module." 的封装前缀
            new_state_dict = {}
            for k, v in state_dict.items():
                new_key = k.replace('module.', '')
                new_state_dict[new_key] = v
            missing, unexpected = self.encoder.load_state_dict(new_state_dict, strict=False)
            if missing:
                print(f"[DualPredictor] 编码器缺少的权重键: {missing}")
            if unexpected:
                print(f"[DualPredictor] 编码器多余的权重键: {unexpected}")
            
        # 3. 彻底冻结编码器梯度（不作为本次训练目标，只做视觉特征抽取）
        for param in self.encoder.parameters():
            param.requires_grad = False
            
        # 4. 构建回归头（MLP Regression Head），输出两个坐标值
        self.regressor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, int(hidden_dim / 2)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim / 2), 2)  # [dz_flat, dz_top]
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        单张图像前向推断
        参数：
            x: (B, 1, H, W) 
        返回：
            preds: (B, 2) 代表 [dz_flat, dz_top] 的距离偏移量
        """
        self.encoder.eval() # 永远确保以验证模式运行提取特征 (BN/Dropout隔离)
        with torch.no_grad():
            features = self.encoder.extract_features(x)
            
        preds = self.regressor(features)
        return preds
