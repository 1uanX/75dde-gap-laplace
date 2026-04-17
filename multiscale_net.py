import torch
import torch.nn as nn
import torch.nn.functional as F

class LaplacianPyramid(nn.Module):
    """
    拉普拉斯金字塔 (Laplacian Pyramid) 提取模块。
    通过下采样提取低/中频，通过上采样作差捕获高频边缘特征。
    将输入的 (B, 1, 75, 75) 图像解构为 L0, L1, L2 三个不同解像度的物理尺度。
    """
    def __init__(self, num_levels=3):
        super(LaplacianPyramid, self).__init__()
        self.num_levels = num_levels # 目前设计为硬编码的3层（L0, L1, L2）
        
    def _downsample(self, x):
        # 使用双线性插值进行降采样，平滑过渡（作用等价于带一定模糊的平均池化）
        # 尺寸将直接减半
        return F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
        
    def _upsample(self, x, target_size):
        # 使用双线性插值放大回指定尺寸
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

    def forward(self, x):
        # G0 (高斯第0层) 就是原始分辨率的 GAF 图像 (75x75)
        G0 = x
        
        # G1 是 G0 的降采样 (75 -> 37x37)
        G1 = self._downsample(G0)
        
        # G2 是 G1 的再次降采样 (37 -> 18x18)
        G2 = self._downsample(G1)
        
        # ———— 拉普拉斯特征解构 (作差) ————
        
        # 最顶层：L2 (低频轮廓特征，平滑度最高，不需要作差)
        # Size: 18x18
        L2 = G2
        
        # 中频层：L1 = G1 减去由 G2 恢复到 G1 尺寸的结果
        # Size: 37x37
        upsampled_G2 = self._upsample(G2, target_size=G1.shape[2:])
        L1 = G1 - upsampled_G2
        
        # 高频层：L0 = G0 减去由 G1 恢复到 G0 尺寸的结果 (通常包含了 GAF 图像上的大量尖锐高频边角纹理)
        # Size: 75x75
        upsampled_G1 = self._upsample(G1, target_size=G0.shape[2:])
        L0 = G0 - upsampled_G1
        
        return L0, L1, L2


class DilatedFCN(nn.Module):
    """
    带空洞卷积的轻量级全卷积网络 (DeepLab-LargeFOV 风格小尺寸重构版)。
    它不仅没有会破坏空间分辨率的全连接层，还特别通过 Dilation > 1 来增大感受野。
    """
    def __init__(self, in_channels=1, out_channels=128):
        super(DilatedFCN, self).__init__()
        # 利用 padding = dilation * (kernel_size - 1) / 2 ，
        # 当 kernel=3 且步长 stride=1 时，padding = dilation 可以让输出维持与输入一致的特征图尺寸。
        
        self.features = nn.Sequential(
            # Layer 1: 常规卷积入门特征提取
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2: 通道维度扩充
            nn.Conv2d(32, 64, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 引入空洞卷积产生大感受野视野 (Dilation=2, Padding=2)
            nn.Conv2d(64, 128, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 4: 超大感受野空洞卷积 (Dilation=4, Padding=4)
            nn.Conv2d(128, out_channels, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # 返回未经过全局池化的 FCN 稠密空间特征矩阵，保留了全部雷达空间相干性
        return self.features(x)


class MultiScaleNet(nn.Module):
    """
    完成多尺度核心前向传播：
    输入的 GAF 图像不仅走一遍拉普拉斯金字塔变成3个图，这些子图还会拥有相互独立的骨干提取器。
    """
    def __init__(self, fcn_out_channels=128):
        super(MultiScaleNet, self).__init__()
        # 第一阶段: 金字塔滤波器生成频域切片图
        self.pyramid = LaplacianPyramid()
        
        # 第二阶段: 此处我们实例化 3 个独立权重 (而非共享权重) 的 FCN，
        # 让网络能针对高频(边缘纹理)、中频(结构段)、低频(基础背景)进行特化学习。
        self.fcn_L0 = DilatedFCN(in_channels=1, out_channels=fcn_out_channels) # 处理 75x75
        self.fcn_L1 = DilatedFCN(in_channels=1, out_channels=fcn_out_channels) # 处理 37x37
        self.fcn_L2 = DilatedFCN(in_channels=1, out_channels=fcn_out_channels) # 处理 18x18
        
    def forward(self, x):
        # x.shape: (B, 1, 75, 75)
        
        # 拆分为三个频率的子特征图像
        L0, L1, L2 = self.pyramid(x)
        
        # 分别灌入对应的特化空洞卷积骨干中
        feat_L0 = self.fcn_L0(L0)
        feat_L1 = self.fcn_L1(L1)
        feat_L2 = self.fcn_L2(L2)
        
        # 返回分别针对大/中/小分辨率图像的高级语义特征张量
        return feat_L0, feat_L1, feat_L2

# ==========================================
# ===         单元测试 (Unit Test)         ===
# ==========================================
if __name__ == "__main__":
    print("🚀 开始多尺度特征网络 (Laplacian Pyramid + Dilated FCN) 测试...")
    
    # 按照上一步得到的 (N, 1, 75, 75) 格式，这里设 Batch Size = 4 (N=4)
    batch_size = 4
    dummy_input = torch.randn(batch_size, 1, 75, 75)
    
    print("-" * 50)
    print(f"📡 拟真输入 GAF 图像张量形状: {dummy_input.shape}")
    
    net = MultiScaleNet()
    
    print("\n▶ 1. 测试拉普拉斯子模块解构...")
    L0, L1, L2 = net.pyramid(dummy_input)
    print(f"  └─ 高频特征 L0 (75x75 作差层) => {L0.shape}")
    print(f"  └─ 中频特征 L1 (降采样作差层)   => {L1.shape}")
    print(f"  └─ 低频特征 L2 (顶层采样低频)   => {L2.shape}")
    
    print("\n▶ 2. 测试全局网络特征提取响应...")
    feat_0, feat_1, feat_2 = net(dummy_input)
    print(f"  └─ 独立通过 DilatedFCN(L0) 输出 => {feat_0.shape}")
    print(f"  └─ 独立通过 DilatedFCN(L1) 输出 => {feat_1.shape}")
    print(f"  └─ 独立通过 DilatedFCN(L2) 输出 => {feat_2.shape}")
    
    print("\n▶ 3. 维度严格校验...")
    # L0不改像素大小，L1降幅为1/2，L2降幅为1/4
    # 空洞卷积模型中由于 padding = dilation，能完美保证特征图大小不再缩水
    assert feat_0.shape == (batch_size, 128, 75, 75)
    assert feat_1.shape == (batch_size, 128, 37, 37) # int(75 / 2)
    assert feat_2.shape == (batch_size, 128, 18, 18) # int(37 / 2)
    
    print("-" * 50)
    print("✅ PyTorch 网络模块测试完美通过！各频段感受野捕获特征图形状严格达标。")
