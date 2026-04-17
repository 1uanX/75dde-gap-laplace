import torch
import torch.nn as nn
import torch.nn.functional as F

class Flatten(nn.Module):
    # 辅助的扁平化层，用于将全局平均池化的 (B, C, 1, 1) 压平给全连接层处理
    def forward(self, x):
        return x.view(x.size(0), -1)

class ChannelAttentionBranch(nn.Module):
    """
    CAB: 通道注意力分支
    全局平均池化 -> MLP (使用降维缩放因子提炼通道间特征关联) 
    """
    def __init__(self, channels, reduction=16):
        super(ChannelAttentionBranch, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels)
            # 注意：BAM 的原始设计在这里不经过激活层，后续统一相加后 Sigmoid
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x)       # -> (B, C, 1, 1)
        y = self.mlp(y)            # -> (B, C)
        return y.view(b, c, 1, 1)  # -> 扩大维度以便广播相加 (B, C, 1, 1)

class SpatialAttentionBranch(nn.Module):
    """
    SAB: 空间注意力分支
    1x1降维卷积 -> 3x3空洞卷积(放大感受野获取空间纹理) -> 1x1降通道至1维
    """
    def __init__(self, channels, reduction=16, dilation_val=4):
        super(SpatialAttentionBranch, self).__init__()
        self.convs = nn.Sequential(
            # 1x1 卷积 压缩通道维度
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            # 3x3 空洞卷积 增大感受野而且不损失分辨率
            nn.Conv2d(channels // reduction, channels // reduction, 3, 
                      padding=dilation_val, dilation=dilation_val),
            nn.ReLU(inplace=True),
            # 再次 1x1 卷积 压成单通道空间全尺寸图
            nn.Conv2d(channels // reduction, 1, 1) 
        )

    def forward(self, x):
        # -> 输出形状为 (B, 1, H, W)
        return self.convs(x)

class BAM(nn.Module):
    """
    BAM (Bottleneck Attention Module)
    融合并行的 CAB 与 SAB 后，对输入特征图附加软注意力权值。
    """
    def __init__(self, channels, reduction=16, dilation_val=4):
        super(BAM, self).__init__()
        self.channel_att = ChannelAttentionBranch(channels, reduction)
        self.spatial_att = SpatialAttentionBranch(channels, reduction, dilation_val)

    def forward(self, x):
        # 1. 通道分支响应矩阵 (B, C, 1, 1)
        channel_out = self.channel_att(x)
        
        # 2. 空间分支响应矩阵 (B, 1, H, W)
        spatial_out = self.spatial_att(x)
        
        # 3. 将 CAB 和 SAB 的输出通过 PyTorch 自动广播机制相加，再通过 Sigmoid 压缩到 [0, 1] 间
        # 加法广播将使得输出张量为 (B, C, H, W) 的密集注意力权重图
        attention_weights = torch.sigmoid(channel_out + spatial_out)
        
        # 4. 将提取出的软注意力（机制上对特征显著位置打 1，不显著位置逼近 0）与原特征矩阵相乘
        out = x * attention_weights
        
        return out


class AttentionFusion(nn.Module):
    """
    多尺度动态融合机制，配有最高层雷达信号分类头
    """
    def __init__(self, in_channels=128, num_classes=5):
        super(AttentionFusion, self).__init__()
        # 对 3 个不同的频带尺寸的特征图设置三个专向 BAM 精炼器
        self.bam_L0 = BAM(channels=in_channels, reduction=16)
        self.bam_L1 = BAM(channels=in_channels, reduction=16)
        self.bam_L2 = BAM(channels=in_channels, reduction=16)
        
        # 分类头模块
        self.gap_layer = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),  # 雷达高频杂波多，加入一定比例的随机失活以抵抗过拟合
            nn.Linear(in_channels, num_classes)
        )

    def forward(self, feat_L0, feat_L1, feat_L2):
        # 步骤 1：对三个尺度的空洞卷积特征图，分别计算注意力融合权重并提纯原始特征
        w_feat_L0 = self.bam_L0(feat_L0)  # Shape (B, 128, 75, 75)
        w_feat_L1 = self.bam_L1(feat_L1)  # Shape (B, 128, 37, 37)
        w_feat_L2 = self.bam_L2(feat_L2)  # Shape (B, 128, 18, 18)
        
        # 步骤 2：上采样 (对齐空间尺寸)，准备融合
        target_shape = w_feat_L0.shape[2:]  # 强行对齐到最大的 75x75
        
        w_feat_L1_up = F.interpolate(w_feat_L1, size=target_shape, mode='bilinear', align_corners=False)
        w_feat_L2_up = F.interpolate(w_feat_L2, size=target_shape, mode='bilinear', align_corners=False)
        
        # 步骤 3：多尺度动态按位相加
        fused_features = w_feat_L0 + w_feat_L1_up + w_feat_L2_up
        
        # 步骤 4：全局平均池化提取成 (B, 128) 一维稠密向量
        out = self.gap_layer(fused_features)
        out = out.view(out.size(0), -1) 
        
        # 步骤 5：注入全连接分类头产生最终每个类别的后验得分 Logits
        logits = self.classifier(out) # Shape: (B, num_classes)
        
        return logits
