import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from pyts.image import GramianAngularField
# 引入第一步编写的模块以测试完整数据流
from pdw_expansion import expand_pdw

class GAFConverter:
    """
    GASF（格拉姆角和场）转换器。
    用于将扩充后的 75 维一维脉冲特征转入极坐标系，并转换为 75x75 二维矩阵图像。
    """
    def __init__(self, image_size=75, method='summation'):
        """
        参数:
        image_size: int, 生成图像的长宽，默认保持 75。
        method: str, 'summation' 表示生成格拉姆角和场 (GASF)。
        """
        # GAF 根据三角函数运算，要求数据范围严格位于 [-1, 1]
        self.scaler = MinMaxScaler(feature_range=(-1, 1))
        self.gaf = GramianAngularField(image_size=image_size, method=method)
        
    def transform(self, data):
        """
        参数:
        data: numpy数组, 形状为 (N, 75)，N 个雷达脉冲，每个包含 75 个特征维度。
        
        输出:
        gaf_images: numpy数组, 形状为 (N, 1, 75, 75)
        """
        # 第一步：在特征维度上进行归一化。
        # 为什么要这样做？雷达特征中，RF可能高达 10^9，而PW可能在 10^-6。
        # 标准的 MinMaxScaler 沿列(axis=0)操作，确保全体脉冲的每一个独立特征值，
        # 都在宏观数据集中被映射到了 [-1, 1] 之间。这避免了极值屏蔽带来的问题。
        normalized_data = self.scaler.fit_transform(data)
        
        # 第二步：将归一化后的一维序列张量投射至极坐标域执行 GASF 余弦角计算。
        # pyts 返回图像形状默认为 (N, 75, 75)
        gaf_images_2d = self.gaf.fit_transform(normalized_data)
        
        # 第三步：为了符合 PyTorch 卷积层 (N, C, H, W) 单通道灰度图规格，增加一个通道维度
        gaf_images = np.expand_dims(gaf_images_2d, axis=1)
        
        return gaf_images

if __name__ == "__main__":
    # ==========================================
    # ===   完整串联管线测试 (Pipeline Test) ===
    # ==========================================
    
    print("🚀 开始雷达信号 PDW特征扩充 & GASF图像投影 串联测试...")
    
    # 按照您的要求，生成 10 个随机脉冲作为输入源
    np.random.seed(42)  # 固定种子保证效果确切复现
    N_pulses = 10
    test_input = np.random.randn(N_pulses, 5) * 10
    
    print("-" * 50)
    print(f"步骤 1: 原始输入脉冲形状     => {test_input.shape} (N, 5)")
    
    # 第一阶段：非线性变换扩维
    try:
        expanded_data = expand_pdw(test_input)
        print(f"步骤 2: 进行非线性多项式扩充 => {expanded_data.shape} (N, 75)")
    except NameError:
        print("❌ 未找到 pdw_expansion，请确保该文件在同一目录下运行。")
        exit()
        
    # 第二阶段：二维图像映射
    gaf_converter = GAFConverter(image_size=75, method='summation')
    gaf_tensor = gaf_converter.transform(expanded_data)
    
    print(f"步骤 3: 转化获取特征融合图像 => {gaf_tensor.shape} (N, C, H, W)")
    print("-" * 50)
    
    # === 校验逻辑 ===
    expected_shape = (10, 1, 75, 75)
    if gaf_tensor.shape == expected_shape:
        print(f"✅ 维度测试完美过关！张量规格符合深度卷积要求: {expected_shape}")
    else:
        print(f"❌ 维度测试抛出异常！期待规格为: {expected_shape}，返回规格为: {gaf_tensor.shape}")
        
    # === 图像保存与直观感受 ===
    print("正在保存首个脉冲信号的归一化 GASF 特征图谱可视化结果...")
    
    first_image = gaf_tensor[0, 0, :, :]  # 取出 N=0 以及 通道C=0 对应的 (75, 75) 图像
    
    # 调用 matplotlib 绘图
    plt.figure(figsize=(7, 6))
    plt.imshow(first_image, cmap='jet', origin='lower')
    plt.title('Gramian Angular Summation Field (GASF)\nPulse Target #1 Feature Space', fontweight='bold')
    plt.colorbar(label='Pixel Reflection Intensity (-1 ~ 1)')
    plt.tight_layout()
    
    save_filename = "gaf_visualization.png"
    plt.savefig(save_filename, dpi=120)
    print(f"✅ 可视化渲染成功：图像已保存至磁盘 -> 当前路径下的 '{save_filename}'")
