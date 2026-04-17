import torch
import numpy as np

# 导入所有自行编写的前置雷达处理与深度映射模块
from pdw_expansion import expand_pdw
from gaf_transform import GAFConverter
from multiscale_net import MultiScaleNet
from attention_fusion import AttentionFusion

def run_forward_pass_test():
    """
    终极整合测试：端到端 (End-to-End) 雷达信号分选
    模拟一整个 Batch 的无结构 PDW 脉冲参数，打通扩容、构图、金字塔特征提取到注意力机制融合。
    """
    print("=" * 60)
    print("🚀 开始：雷达信号深度分选全链路端到端联合测试 🚀")
    print("=" * 60)
    
    # 按照您的要求部署假定环境：Batch Size = 32，包含5个基础特征的PDW
    batch_size = 32
    num_features = 5
    num_classes = 5  # 假设雷达分类场景中存在 5 个预定义的信号体制类
    
    # === [第 1 步]：PDW 生成与 75维非线性扩充 ===
    np.random.seed(42)
    # 模拟输入 (32, 5) 的 numpy array
    raw_pdw_input = np.random.randn(batch_size, num_features) * 10
    print(f"[阶段 1] 预备 PDW 接收 -> 输入信号源尺寸:\n  └─ {raw_pdw_input.shape}")
    
    # 调用自行编修的第一模块做14维拓展
    expanded_features = expand_pdw(raw_pdw_input)
    print(f"\n[阶段 2] 非线性物理特性重构 (pdw_expansion) -> 拓展特征集尺寸:\n  └─ {expanded_features.shape}")
    
    # === [第 2 步]：GAF 构图化 ===
    gaf_converter = GAFConverter(image_size=75, method='summation')
    gaf_arr = gaf_converter.transform(expanded_features)
    
    # 必须跨界转换：将 NumPy 转录为 PyTorch Tensor 以导入后续分类网络
    # 注意把格式设置为 float32 免受参数截断报错
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gaf_tensor = torch.tensor(gaf_arr, dtype=torch.float32).to(device)
    
    print(f"\n[阶段 3] 软角场变换 (GASF) 并导入张量计算集群 -> 单通道热力底图尺寸:\n  └─ {gaf_tensor.shape}")
    
    # === [第 3 步]：多尺度拉普拉斯结构与空洞卷积特征过滤 ===
    # fcn_out_channels 取一个中等量级的层数 (比如 128)
    channels_per_scale = 128
    multiscale_extractor = MultiScaleNet(fcn_out_channels=channels_per_scale).to(device)
    
    # 将模型调入评估模式，防止 BatchNormalization 的移动平均变化
    multiscale_extractor.eval()
    with torch.no_grad():
        feat_L0, feat_L1, feat_L2 = multiscale_extractor(gaf_tensor)
        
    print(f"\n[阶段 4] 拉普拉斯金字塔频解与深层特征提纯 (MultiScaleNet) -> 频段剥离尺寸:")
    print(f"  └─ L0 (频段1/高分辨率边缘): {feat_L0.shape}")
    print(f"  └─ L1 (频段2/中分辨率结构): {feat_L1.shape}")
    print(f"  └─ L2 (频段3/极低分辨率背景): {feat_L2.shape}")
    
    # === [第 4 步]：BAM 注意力焦点聚集与分类得分预测 ===
    attention_fusion = AttentionFusion(in_channels=channels_per_scale, num_classes=num_classes).to(device)
    attention_fusion.eval()
    
    with torch.no_grad():
        classification_logits = attention_fusion(feat_L0, feat_L1, feat_L2)
        
    print(f"\n[阶段 5] 全频带协同融合分析并打分分类 (BAM Fusion) -> 最终模型输出判决评分矩阵:")
    print(f"  └─ Logits (对应5种雷达体制的分数概率预测): {classification_logits.shape}")
    
    # === 计算模型物理参数总计与内存开支 ===
    # 需要把多尺度的骨干卷积和最后用于提炼的注意力层参数全部加上
    params_backbone = sum(p.numel() for p in multiscale_extractor.parameters())
    params_fusion   = sum(p.numel() for p in attention_fusion.parameters())
    total_params_num = params_backbone + params_fusion
    
    print("=" * 60)
    print(f"🎉 阶段性成果校验通过：网络完美吃下 Numpy 雷达字并输出 (Batch_size={batch_size}, Classes={num_classes}) 概率矩阵。")
    print(f"🧮 深度模型参数汇总量 (Parameters Cost): {total_params_num:,} 个权值。")
    print("=" * 60)

if __name__ == "__main__":
    run_forward_pass_test()
