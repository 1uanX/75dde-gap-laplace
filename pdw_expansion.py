import numpy as np

def expand_pdw(pdw_data):
    """
    对雷达脉冲描述字（PDW）数据进行特征扩充。
    
    输入: 
    pdw_data: numpy数组，形状为 (N, 5)，
              N 表示脉冲的数量，5 个基础特征分别为：DTOA, RF, PW, PA, DOA
              
    输出:
    expanded_data: numpy数组，形状为 (N, 75)，
                   包含原始 5 维特征和经过 14 种数学变换后的 70 维新特征。
    """
    eps = 1e-8  # 小常数，防止对数运算时由于输入为0导致溢出(分母为0或无穷负)
    
    # 用于存放所有特征矩阵的列表，初始化先放入原始的基础特征
    features = [pdw_data]
    
    # 1. 绝对值 (Absolute value)
    features.append(np.abs(pdw_data))
    
    # 2. 正弦 (Sine)
    features.append(np.sin(pdw_data))
    
    # 3. 余弦 (Cosine)
    features.append(np.cos(pdw_data))
    
    # 4. 正切 (Tangent)
    features.append(np.tan(pdw_data))
    
    # 5. 反正弦 (Arcsine) - 注意：限制输入在[-1, 1]范围内以避免产生NaN（空值）
    features.append(np.arcsin(np.clip(pdw_data, -1.0, 1.0)))
    
    # 6. 反余弦 (Arccosine) - 同样限制范围在[-1, 1]
    features.append(np.arccos(np.clip(pdw_data, -1.0, 1.0)))
    
    # 7. 反正切 (Arctangent)
    features.append(np.arctan(pdw_data))
    
    # 8. 自然对数 (Natural logarithm) - 取绝对值加小常数，防止原始特征中有负数或零
    features.append(np.log(np.abs(pdw_data) + eps))
    
    # 9. 以10为底的对数 (Logarithm base 10)
    features.append(np.log10(np.abs(pdw_data) + eps))
    
    # 10. 平方 (Square)
    features.append(np.square(pdw_data))
    
    # 11. 立方 (Cube)
    features.append(np.power(pdw_data, 3))
    
    # 12. 开平方 (Square root) - 执行前先取绝对值防止输入负数产生无效值
    features.append(np.sqrt(np.abs(pdw_data)))
    
    # 13. 指数 (Exponential) - 为了防止计算 e^x 产生数值溢出导致无穷大，限制最大值约为700（浮点数极限）
    features.append(np.exp(np.clip(pdw_data, -700.0, 700.0)))
    
    # 14. 双曲正弦 (Hyperbolic sine) - 同样为了防止极值溢出，加入了限幅操作
    features.append(np.sinh(np.clip(pdw_data, -700.0, 700.0)))
    
    # 将包含 15 个形状为 (N, 5) 矩阵的列表在列方向（axis=1）上进行拼接
    # 拼装后的列数: 1(原始) * 5 + 14(变换数) * 5 = 75
    expanded_data = np.concatenate(features, axis=1)
    
    return expanded_data

if __name__ == "__main__":
    # === 测试代码区 ===
    
    # 设置随机数种子，确保每次运行结果可复现
    np.random.seed(42)
    
    # 模拟生成 10 个脉冲的特征（乘10是为了放大数值范围测试算法的鲁棒性）
    N_pulses = 10
    # 生成形状为 (10, 5) 的数据作为测试输入
    test_pdw_input = np.random.randn(N_pulses, 5) * 10 
    
    print("-" * 50)
    print(f"输入PDW特征矩阵形状: {test_pdw_input.shape}")
    print(f"前2个脉冲的原始特征数据示例:\n{test_pdw_input[:2]}")
    print("-" * 50)
    
    # 调用特征扩充函数
    expanded_output = expand_pdw(test_pdw_input)
    
    print(f"特征扩充后输出矩阵形状: {expanded_output.shape}")
    
    # 验证形状是否严格等于预期
    expected_shape = (N_pulses, 75)
    
    if expanded_output.shape == expected_shape:
        print(f"✅ 测试通过！输出形状严格为 {expected_shape}。")
    else:
        print(f"❌ 测试失败！期望形状为 {expected_shape}，但实际得到的形状为 {expanded_output.shape}")
        
    # Python 内置断言处理，万一错误可以在开发时直接抛出异常
    assert expanded_output.shape == expected_shape, f"Shape mismatch: {expanded_output.shape}"
