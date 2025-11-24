import numpy as np
import pandas as pd
from scipy.optimize import fsolve

def test_krec_stability():
    """
    测试不同K_rec值的数值稳定性，找到合适的参数范围
    """
    
    # 基本参数
    a_osc = 0.5
    a_rest = 1.1
    b = 0.8
    I_ext = 0.5
    N = 148
    
    # 加载SC矩阵
    SC = pd.read_csv('fengling_SC.csv', header=None, sep=r'\s+').values
    SC = SC / np.nanmax(SC)
    
    # 计算不稳定点
    def find_fixed_point(a_val):
        def equations(p):
            v, w = p
            eq1 = v - v**3 / 3 - w + I_ext
            eq2 = v + a_val - b * w
            return (eq1, eq2)
        v_c, w_c = fsolve(equations, (0.0, 0.0))
        return v_c, w_c
    
    v_c_osc, w_c_osc = find_fixed_point(a_osc)
    v_c_rest, w_c_rest = find_fixed_point(a_rest)
    
    print(f"不动点分析:")
    print(f"  振荡节点 (a={a_osc}): v_c={v_c_osc:.3f}, w_c={w_c_osc:.3f}")
    print(f"  静息节点 (a={a_rest}): v_c={v_c_rest:.3f}, w_c={w_c_rest:.3f}")
    
    # 估算振荡节点的典型v值
    # 在limit cycle上，v的范围大概是[-2, 2]
    v_osc_range = [-2, 2]
    print(f"  振荡节点v值范围: {v_osc_range}")
    
    # 分析网络输入的范围
    print(f"\n网络输入分析:")
    
    # 假设5个随机振荡节点
    np.random.seed(42)
    osc_indices = np.random.choice(N, 5, replace=False)
    
    # 对每个静息节点，计算来自振荡节点的连接强度
    rest_indices = np.setdiff1d(np.arange(N), osc_indices)
    max_inputs = []
    
    for rest_idx in rest_indices:
        input_strength = np.sum(SC[rest_idx, osc_indices])
        max_inputs.append(input_strength)
    
    max_inputs = np.array(max_inputs)
    
    print(f"  静息节点接收连接强度统计:")
    print(f"    最大: {np.max(max_inputs):.6f}")
    print(f"    平均: {np.mean(max_inputs):.6f}")
    print(f"    标准差: {np.std(max_inputs):.6f}")
    
    # 测试不同K_rec值下的最大可能调控
    print(f"\n稳定性分析:")
    
    test_krecs = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    
    for krec in test_krecs:
        # 最极端情况：所有振荡节点都在峰值，且有最强连接的静息节点
        max_possible_input = np.max(max_inputs) * max(v_osc_range)  # 最大连接 × 最大v值
        max_a_modulation = (krec / N) * max_possible_input
        min_effective_a = a_rest - max_a_modulation
        
        # 检查是否会导致a_effective变为负数或过小
        stability_warning = ""
        if min_effective_a < 0:
            stability_warning = " ⚠️ 可能不稳定 (a_eff < 0)"
        elif min_effective_a < 0.2:
            stability_warning = " ⚠️ 可能过度招募"
        elif min_effective_a > 0.9:
            stability_warning = " ❌ 招募能力不足"
        else:
            stability_warning = " ✅ 可能合适"
            
        print(f"  K_rec={krec:4d}: max_modulation={max_a_modulation:.3f}, min_a_eff={min_effective_a:.3f}{stability_warning}")
    
    # 找到目标范围
    print(f"\n寻找目标K_rec范围:")
    target_a_changes = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # 不同的招募强度
    
    for target_change in target_a_changes:
        # 使用平均连接强度和中等v值
        avg_input = np.mean(max_inputs) * 1.0  # v = 1.0 作为中等振荡强度
        required_krec = target_change * N / avg_input if avg_input > 0 else float('inf')
        
        resulting_a = a_rest - target_change
        recruitment_level = ""
        if resulting_a <= 0.5:
            recruitment_level = "强招募"
        elif resulting_a <= 0.7:
            recruitment_level = "中等招募"
        elif resulting_a <= 0.9:
            recruitment_level = "弱招募"
        else:
            recruitment_level = "几乎无招募"
            
        print(f"  目标Δa={target_change:.1f} → a_eff={resulting_a:.1f} ({recruitment_level}): 需要K_rec≈{required_krec:.0f}")

if __name__ == "__main__":
    test_krec_stability() 