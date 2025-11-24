#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
演示脚本：单节点动力学 - 健康态 vs 病理态

展示模型的核心行为：
1. 健康态：低幅度活动，M被快速清除
2. 病理态：周期性爆发，M累积导致阈值降低

作者：Lei Jiaxin
日期：2025-10-05
"""

import numpy as np
import matplotlib.pyplot as plt
from neural_mass_model import NeuralMassModel, get_default_params
from visualization_tools import plot_timeseries, plot_3d_trajectory, plot_phase_planes

print("=" * 70)
print("单节点神经群体模型演示")
print("对比：健康态 vs 病理态")
print("=" * 70)

# ==============================================================================
# 实验1：健康态（G=1.0，胶质细胞功能正常）
# ==============================================================================

print("\n[实验1] 健康态仿真")
print("-" * 70)

params_healthy = get_default_params()
params_healthy['G'] = 1.0  # 健康的胶质细胞功能
params_healthy['k_M'] = 2.0  # 正常的M调制强度

print(f"参数设置：")
print(f"  - G (胶质细胞功能) = {params_healthy['G']}")
print(f"  - k_M (M调制强度) = {params_healthy['k_M']}")
print(f"  - alpha (M驱动强度) = {params_healthy['alpha']}")

model_healthy = NeuralMassModel(N_nodes=1, params=params_healthy, random_seed=42)
results_healthy = model_healthy.simulate(T_total=20.0, dt=1e-4, save_interval=10)

print(f"\n结果统计：")
print(f"  E范围: [{results_healthy['E'].min():.4f}, {results_healthy['E'].max():.4f}]")
print(f"  I范围: [{results_healthy['I'].min():.4f}, {results_healthy['I'].max():.4f}]")
print(f"  M范围: [{results_healthy['M'].min():.4f}, {results_healthy['M'].max():.4f}]")
print(f"  A范围: [{results_healthy['A'].min():.4f}, {results_healthy['A'].max():.4f}]")
print(f"  R范围: [{results_healthy['R'].min():.4f}, {results_healthy['R'].max():.4f}]")

# 保存图表
plot_timeseries(results_healthy, 
               save_path='outputs/stage1/demo_single_healthy_timeseries.png',
               show=False)

plot_3d_trajectory(results_healthy,
                  save_path='outputs/stage1/demo_single_healthy_trajectory.png',
                  show=False)

plot_phase_planes(results_healthy,
                 save_path='outputs/stage1/demo_single_healthy_phases.png',
                 show=False)

# ==============================================================================
# 实验2：病理态（G=0.3，胶质细胞功能受损）
# ==============================================================================

print("\n[实验2] 病理态仿真")
print("-" * 70)

params_epileptic = get_default_params()
# 病理态参数：癫痫样高兴奋态
# 机制：胶质功能受损 → M累积 → 阈值降低 → 持续高兴奋
params_epileptic.update({
    # 微环境：胶质功能显著受损
    'G': 0.08,          # 胶质清除效率↓
    'k_M': 6.0,         # M对阈值的强调制
    'alpha': 1.5,       # M累积驱动
    'tau_M': 1.0,       # M时间常数
    
    # 适应：负反馈机制
    'tau_A': 2.5,       # A时间常数
    'beta_E': 5.,      # E→A驱动
    'beta_I': 1.5,      # I→A驱动
    'g_A': .5,         # A→I增益
    
    # 资源：代谢消耗
    'tau_R': 120.0,     # R恢复慢
    'eta': 0.04,        # R消耗率
    'R_half': 0.6,      # R半激活点
    
    # 神经群体：易激性↑
    'S_max': 8.0,       # 最大发放率↑
    'theta': 2.5,       # 激活阈值↓
    'sigma': 0.4,       # 激活斜率
    'w_EE': 24.0,       # E-E连接增强
    'w_EI': 8.0,        # E-I反馈减弱
    'w_IE': 20.0,       # I-E兴奋增强
    'w_II': 2.0,        # I-I抑制减弱
})

print(f"参数设置：")
print(f"  - G (胶质细胞功能) = {params_epileptic['G']} [重度受损]")
print(f"  - k_M (M调制强度) = {params_epileptic['k_M']} [大幅增强]")
print(f"  - S_max (最大发放率) = {params_epileptic['S_max']} [增强]")
print(f"  - theta (激活阈值) = {params_epileptic['theta']} [降低]")
print("\n使用初始脉冲触发癫痫样活动...")

# 定义触发脉冲：在t=1s施加短脉冲
def trigger_pulse(t, node_idx):
    if 1.0 <= t <= 1.2:
        return 8.0
    return 0.0

model_epileptic = NeuralMassModel(N_nodes=1, params=params_epileptic, random_seed=42)
results_epileptic = model_epileptic.simulate(
    T_total=20.0,
    dt=1e-4,
    save_interval=10,
    I_ext_func=trigger_pulse,
    show_progress=False
)

print(f"\n结果统计：")
print(f"  E范围: [{results_epileptic['E'].min():.4f}, {results_epileptic['E'].max():.4f}]")
print(f"  I范围: [{results_epileptic['I'].min():.4f}, {results_epileptic['I'].max():.4f}]")
print(f"  M范围: [{results_epileptic['M'].min():.4f}, {results_epileptic['M'].max():.4f}]")
print(f"  A范围: [{results_epileptic['A'].min():.4f}, {results_epileptic['A'].max():.4f}]")
print(f"  R范围: [{results_epileptic['R'].min():.4f}, {results_epileptic['R'].max():.4f}]")

# 保存图表
plot_timeseries(results_epileptic,
               save_path='outputs/stage1/demo_single_epileptic_timeseries.png',
               show=False)

plot_3d_trajectory(results_epileptic,
                  save_path='outputs/stage1/demo_single_epileptic_trajectory.png',
                  show=False)

plot_phase_planes(results_epileptic,
                 save_path='outputs/stage1/demo_single_epileptic_phases.png',
                 show=False)

# ==============================================================================
# 对比图：并排显示关键变量
# ==============================================================================

print("\n[对比分析] 生成对比图...")

fig, axes = plt.subplots(3, 2, figsize=(14, 10))

t_h = results_healthy['t']
t_e = results_epileptic['t']

variables = ['E', 'M', 'A']
labels = ['Excitatory (E)', 'Modulation (M)', 'Adaptation (A)']
colors_h = ['darkblue', 'darkgreen', 'darkorange']
colors_e = ['red', 'lime', 'gold']

for idx, (var, label) in enumerate(zip(variables, labels)):
    # 健康态
    ax = axes[idx, 0]
    ax.plot(t_h, results_healthy[var][:, 0], color=colors_h[idx], linewidth=2)
    ax.set_ylabel(label, fontweight='bold')
    ax.grid(True, alpha=0.3)
    if idx == 0:
        ax.set_title('Healthy State (G=1.0)', fontweight='bold', fontsize=12)
    if idx == 2:
        ax.set_xlabel('Time (s)', fontweight='bold')
    
    # 病理态
    ax = axes[idx, 1]
    ax.plot(t_e, results_epileptic[var][:, 0], color=colors_e[idx], linewidth=2)
    ax.set_ylabel(label, fontweight='bold')
    ax.grid(True, alpha=0.3)
    if idx == 0:
        ax.set_title('Epileptic State (G=0.3)', fontweight='bold', fontsize=12)
    if idx == 2:
        ax.set_xlabel('Time (s)', fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/stage1/demo_single_comparison.png', dpi=300, bbox_inches='tight')
print("对比图已保存至: outputs/stage1/demo_single_comparison.png")

# ==============================================================================
# 总结
# ==============================================================================

print("\n" + "=" * 70)
print("演示完成！")
print("=" * 70)

print("\n关键发现：")
print("1. 健康态：")
print(f"   - E保持低水平（峰值: {results_healthy['E'].max():.3f}）")
print(f"   - M被快速清除（峰值: {results_healthy['M'].max():.3f}）")
print(f"   - 系统稳定在低活动不动点")

print("\n2. 病理态：")
print(f"   - E出现高幅度活动（峰值: {results_epileptic['E'].max():.3f}）")
print(f"   - M累积到更高水平（峰值: {results_epileptic['M'].max():.3f}）")
print(f"   - M的累积降低阈值，触发病理性放电")

print("\n3. 生理机制：")
print("   - G↓ → M清除变慢 → M累积 → 阈值降低 → 易激发")
print("   - 这模拟了胶质细胞K+清除功能受损导致的癫痫")

print("\n输出文件位置：outputs/stage1/")
print("  - demo_single_healthy_*.png (健康态)")
print("  - demo_single_epileptic_*.png (病理态)")
print("  - demo_single_comparison.png (对比)")

print("\n" + "=" * 70)
