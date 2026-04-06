"""
PI-CL 编码器：ResNet-18/EfficientNet-B0 骨干 + MLP投影头
输出离焦感知的对比学习表征
"""
import torch
import torch.nn as nn
import torchvision.models as models


class ProjectionHead(nn.Module):
    """
    MLP投影头：将骨干特征映射到对比学习空间
    结构: Linear→BN→ReLU→Linear→BN→ReLU→Linear
    维度: 512 → 256 → 128
    """

    def __init__(self, in_dim: int = 512, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        layers = []
        current_dim = in_dim
        for i, dim in enumerate(hidden_dims):
            layers.append(nn.Linear(current_dim, dim))
            if i < len(hidden_dims) - 1:
                layers.append(nn.BatchNorm1d(dim))
                layers.append(nn.ReLU(inplace=True))
            current_dim = dim

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        """
        参数:
            x: (B, in_dim)
        返回:
            z: (B, proj_dim) L2归一化的投影特征
        """
        z = self.mlp(x)
        z = nn.functional.normalize(z, dim=-1)  # L2归一化
        return z


class PICLEncoder(nn.Module):
    """
    物理信息对比学习编码器

    包含:
        1. 骨干网络 f_θ（ResNet-18 或 EfficientNet-B0）
        2. MLP投影头 h_θ（用于对比学习，推理时可丢弃）
        3. 特征提取接口（RL阶段使用骨干输出）

    输入: (B, 1, 224, 224) 灰度patch
    骨干输出: (B, 512) 表征向量
    投影输出: (B, 128) 归一化投影向量
    """

    def __init__(self, backbone: str = 'resnet18', feature_dim: int = 512,
                 proj_dims: list = None, pretrained: bool = True):
        """
        参数:
            backbone: 'resnet18' 或 'efficientnet_b0'
            feature_dim: 骨干输出维度
            proj_dims: 投影头各层维度
            pretrained: 是否使用ImageNet预训练权重
        """
        super().__init__()
        if proj_dims is None:
            proj_dims = [512, 256, 128]

        self.feature_dim = feature_dim
        self.proj_dim = proj_dims[-1]

        # ---------- 骨干网络 ----------
        if backbone == 'resnet18':
            base = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            # 修改第一层以接受单通道输入
            base.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2,
                                   padding=3, bias=False)
            # 如果使用预训练权重，将3通道权重平均到1通道
            if pretrained:
                with torch.no_grad():
                    orig_weight = models.resnet18(
                        weights=models.ResNet18_Weights.DEFAULT
                    ).conv1.weight
                    base.conv1.weight.copy_(orig_weight.mean(dim=1, keepdim=True))

            # 移除最后的FC层，保留到avgpool
            self.backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
                base.avgpool, nn.Flatten()
            )
            backbone_out_dim = 512

        elif backbone == 'efficientnet_b0':
            base = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )
            # 修改第一层为单通道
            orig_conv = base.features[0][0]
            base.features[0][0] = nn.Conv2d(
                1, orig_conv.out_channels,
                kernel_size=orig_conv.kernel_size,
                stride=orig_conv.stride,
                padding=orig_conv.padding,
                bias=False
            )
            if pretrained:
                with torch.no_grad():
                    base.features[0][0].weight.copy_(
                        orig_conv.weight.mean(dim=1, keepdim=True)
                    )

            self.backbone = nn.Sequential(
                base.features,
                base.avgpool,
                nn.Flatten()
            )
            backbone_out_dim = 1280
        else:
            raise ValueError(f"不支持的骨干网络: {backbone}")

        # 如果骨干输出维度 != feature_dim，添加适配层
        if backbone_out_dim != feature_dim:
            self.adapter = nn.Sequential(
                nn.Linear(backbone_out_dim, feature_dim),
                nn.ReLU(inplace=True)
            )
        else:
            self.adapter = nn.Identity()

        # ---------- 投影头 ----------
        self.projection_head = ProjectionHead(feature_dim, proj_dims)

    def forward(self, x: torch.Tensor, return_projection: bool = True):
        """
        前向传播

        参数:
            x: (B, 1, H, W) 灰度图像
            return_projection: 是否返回投影特征（训练时True，RL推理时False）
        返回:
            如果 return_projection=True:
                features: (B, feature_dim) 骨干特征
                projections: (B, proj_dim) 投影特征
            否则:
                features: (B, feature_dim) 骨干特征
        """
        features = self.backbone(x)
        features = self.adapter(features)

        if return_projection:
            projections = self.projection_head(features)
            return features, projections
        else:
            return features

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        仅提取骨干特征（RL阶段使用，冻结权重）

        参数:
            x: (B, 1, H, W) 灰度图像
        返回:
            features: (B, feature_dim) 骨干特征
        """
        return self.forward(x, return_projection=False)
