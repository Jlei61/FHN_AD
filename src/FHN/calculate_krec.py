import numpy as np
import pandas as pd

def calculate_optimal_krec():
    """
    计算合理的K_rec值，使得网络调控能够将a从1.1调节到0.5
    调控幅度目标：Δa = 1.1 - 0.5 = 0.6
    """
    
    # 加载SC矩阵
    print("加载结构连接矩阵...")
    SC = pd.read_csv('fengling_SC.csv', header=None, sep='\s+').values
    SC = SC / np.nanmax(SC)  # 归一化
    
    N = SC.shape[0]
    print(f"网络大小: {N} 个节点")
    
    # 分析SC矩阵的统计特性
    print(f"\nSC矩阵统计:")
    print(f"  最大值: {np.max(SC):.6f}")
    print(f"  平均值: {np.mean(SC):.6f}")
    print(f"  标准差: {np.std(SC):.6f}")
    
    # 计算每个节点的入度强度（被其他节点影响的总强度）
    in_strength = np.sum(SC, axis=1)  # SC @ ones_vector
    print(f"\n入度强度统计:")
    print(f"  最大入度强度: {np.max(in_strength):.6f}")
    print(f"  最小入度强度: {np.min(in_strength):.6f}")
    print(f"  平均入度强度: {np.mean(in_strength):.6f}")
    print(f"  标准差: {np.std(in_strength):.6f}")
    
    # 更现实的振荡节点v值估算
    # FHN振荡的峰值通常在1.5-2.0左右
    v_osc_peak = 1.8  # 振荡峰值
    v_osc_avg = 0.5   # 振荡平均值（考虑正负摆动）
    
    print(f"\n振荡节点估算（更现实）:")
    print(f"  振荡峰值v: {v_osc_peak}")
    print(f"  振荡平均v: {v_osc_avg}")
    
    # 假设有5个振荡节点，其他都是静息节点
    n_oscillating = 5
    
    # 选择具有代表性的静息节点来分析
    # 我们需要找到那些与振荡节点连接较强的静息节点
    print(f"\n分析最容易被招募的静息节点:")
    
    # 简化：使用随机选择的5个节点作为振荡节点来估算
    np.random.seed(42)
    osc_indices = np.random.choice(N, n_oscillating, replace=False)
    print(f"  假设振荡节点索引: {osc_indices}")
    
    # 对每个非振荡节点，计算它从振荡节点处接收的总输入
    rest_indices = np.setdiff1d(np.arange(N), osc_indices)
    inputs_from_oscillators = []
    
    for rest_idx in rest_indices:
        input_strength = np.sum(SC[rest_idx, osc_indices])
        inputs_from_oscillators.append(input_strength)
    
    inputs_from_oscillators = np.array(inputs_from_oscillators)
    
    print(f"  静息节点从振荡节点接收输入统计:")
    print(f"    最大: {np.max(inputs_from_oscillators):.6f}")
    print(f"    最小: {np.min(inputs_from_oscillators):.6f}")
    print(f"    平均: {np.mean(inputs_from_oscillators):.6f}")
    print(f"    前10%分位数: {np.percentile(inputs_from_oscillators, 90):.6f}")
    
    # 计算不同情况下的K_rec需求
    target_a_change = 0.6  # 从1.1降到0.5
    
    print(f"\n基于不同v值和连接强度的K_rec计算:")
    
    scenarios = [
        ("平均连接 + 平均v", np.mean(inputs_from_oscillators), v_osc_avg),
        ("平均连接 + 峰值v", np.mean(inputs_from_oscillators), v_osc_peak),
        ("强连接 + 平均v", np.percentile(inputs_from_oscillators, 90), v_osc_avg),
        ("强连接 + 峰值v", np.percentile(inputs_from_oscillators, 90), v_osc_peak),
        ("最强连接 + 峰值v", np.max(inputs_from_oscillators), v_osc_peak),
    ]
    
    recommended_krecs = []
    
    for scenario_name, connection_strength, v_value in scenarios:
        network_input = connection_strength * v_value
        if network_input > 0:
            required_krec = target_a_change * N / network_input
            recommended_krecs.append(required_krec)
            print(f"  {scenario_name}:")
            print(f"    连接强度: {connection_strength:.6f}")
            print(f"    v值: {v_value:.3f}")
            print(f"    网络输入: {network_input:.6f}")
            print(f"    所需K_rec: {required_krec:.1f}")
        else:
            print(f"  {scenario_name}: 网络输入为0，无法计算")
    
    # 给出最终推荐
    if recommended_krecs:
        min_rec_krec = min(recommended_krecs)
        max_rec_krec = max(recommended_krecs)
        median_krec = np.median(recommended_krecs)
        
        print(f"\n最终推荐:")
        print(f"  保守估计 (最容易招募): K_rec ≈ {min_rec_krec:.0f}")
        print(f"  中位数估计: K_rec ≈ {median_krec:.0f}")
        print(f"  激进估计 (最难招募): K_rec ≈ {max_rec_krec:.0f}")
        print(f"  实用建议: K_rec ∈ [{min_rec_krec*0.5:.0f}, {min_rec_krec*2:.0f}]")
    
    # 验证：使用推荐的K_rec值范围
    print(f"\n验证推荐K_rec值的效果:")
    test_krecs = [500, 1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000]
    avg_network_input = np.mean(inputs_from_oscillators) * v_osc_avg
    
    for krec in test_krecs:
        actual_modulation = (krec / N) * avg_network_input
        resulting_a = 1.1 - actual_modulation
        status = ""
        if resulting_a <= 0.5:
            status = " ← 足够招募"
        elif resulting_a <= 0.8:
            status = " ← 部分招募"
        
        print(f"  K_rec={krec:5d}: a_modulation={actual_modulation:.3f}, a_effective={resulting_a:.3f}{status}")
    
    return median_krec if recommended_krecs else None

if __name__ == "__main__":
    optimal_krec = calculate_optimal_krec() 