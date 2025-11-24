#!/usr/bin/env python3
"""
最终癫痫参数测试：用脉冲触发爆发
"""

from neural_mass_model import NeuralMassModel, get_default_params
import numpy as np
import matplotlib.pyplot as plt
import os

# 病理态参数 - 修正时间尺度为毫秒级
params_ep = get_default_params()
params_ep.update({
    # 胶质功能受损 → M累积（毫秒级）
    'G': 0.18,
    'k_M': 6.0,
    'alpha': 2.0,      # 增强M驱动（1.5→2.0）
    'tau_M': 0.02,      # 200ms - 快速累积
    
    # 适应抑制（毫秒级，但减弱强度！）
    'tau_A': 0.05,     # 150ms（稍慢，原100ms）
    'beta_E': 5.0,     # **大幅降低**（原7.0→2.0）防止A过度累积
    'beta_I': 2.3,
    'g_A': 0.5,        # **降低抑制**（原1.5→0.8）
    
    # 资源调控（加快恢复）
    'tau_R': 60.0,     # 1分钟（原120s）- 更快恢复
    'eta': 0.03,       # 降低消耗（原0.04→0.03）
    'R_half': 0.6,
    
    # 易激性↑
    'S_max': 8.0,
    'theta': 2.5,
    'sigma': 0.4,
    'w_EE': 20.0,
    'w_EI': 15.0,
    'w_IE': 20.0,
    'w_II': 2.0,
})

# 定义初始触发脉冲
def trigger_pulse(t, node_idx):
    """在t=1s施加短脉冲触发首次爆发"""
    if 1.0 <= t <= 1.2:
        return 8.0
    return 0.0

print("=== 癫痫样爆发测试（脉冲触发）===")
print(f"参数: G={params_ep['G']}, k_M={params_ep['k_M']}, S_max={params_ep['S_max']}, theta={params_ep['theta']}")

model = NeuralMassModel(N_nodes=1, params=params_ep, random_seed=42)
res = model.simulate(
    T_total=40.0,
    dt=1e-4,
    save_interval=10,
    I_ext_func=trigger_pulse,
    show_progress=False
)

E = res['E'][:, 0]
I = res['I'][:, 0]
M = res['M'][:, 0]
A = res['A'][:, 0]
R = res['R'][:, 0]
LFP = res['LFP'][:, 0]
t = res['t']

print(f"\nE: min={E.min():.2f}, max={E.max():.2f}, mean={E.mean():.2f}, std={E.std():.2f}")
print(f"M: max={M.max():.3f}")
print(f"A: max={A.max():.3f}")
print(f"R: min={R.min():.3f}")

# 爆发检测
threshold = 3.0
bursts = E > threshold
burst_trans = np.diff(bursts.astype(int))
burst_starts = np.where(burst_trans == 1)[0]
burst_ends = np.where(burst_trans == -1)[0]

print(f"\n爆发检测（阈值={threshold}）：{len(burst_starts)} 次")
if len(burst_starts) > 1:
    intervals = np.diff(burst_starts) * 10 * 1e-4
    print(f"间隔: {intervals.mean():.2f}s ± {intervals.std():.2f}s")

# 绘制详细图
fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(6, 2, hspace=0.35, wspace=0.25)

# 左列：完整时间序列
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(t, E, 'b-', linewidth=1.5, label='E (Excitatory)', alpha=0.8)
ax1.plot(t, I, 'r-', linewidth=1.2, label='I (Inhibitory)', alpha=0.7)
ax1.axhline(y=threshold, color='gray', linestyle='--', alpha=0.4, label=f'Threshold={threshold}')
ax1.fill_between(t, 0, E, where=(E > threshold), alpha=0.2, color='red')
ax1.set_ylabel('E & I Activity', fontsize=11, fontweight='bold')
ax1.set_title(f'E-I Dynamics (E peak={E.max():.1f}, I peak={I.max():.1f}, bursts={len(burst_starts)})', fontsize=10)
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
ax2.plot(t, M, 'orange', linewidth=1.2)
ax2.set_ylabel('M Factor', fontsize=11, fontweight='bold')
ax2.set_title(f'Microenvironment Modulation (peak={M.max():.2f})', fontsize=10)
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
ax3.plot(t, A, 'green', linewidth=1.2)
ax3.set_ylabel('A Factor', fontsize=11, fontweight='bold')
ax3.set_title(f'Adaptation (peak={A.max():.2f})', fontsize=10)
ax3.grid(True, alpha=0.3)

ax4 = fig.add_subplot(gs[3, 0], sharex=ax1)
ax4.plot(t, R, 'purple', linewidth=1.2)
ax4.set_ylabel('R Level', fontsize=11, fontweight='bold')
ax4.set_title(f'Resource (min={R.min():.3f})', fontsize=10)
ax4.grid(True, alpha=0.3)

ax5 = fig.add_subplot(gs[4, 0], sharex=ax1)
ax5.plot(t, LFP, 'k-', linewidth=1.0)
ax5.set_ylabel('LFP', fontsize=11, fontweight='bold')
ax5.set_xlabel('Time (s)', fontsize=11)
ax5.set_title('Local Field Potential', fontsize=10)
ax5.grid(True, alpha=0.3)

# 右列：相空间
ax6 = fig.add_subplot(gs[0:2, 1])
scatter = ax6.scatter(E, M, c=t, cmap='viridis', s=3, alpha=0.6)
ax6.set_xlabel('E', fontsize=11)
ax6.set_ylabel('M', fontsize=11)
ax6.set_title('E-M Phase Plane', fontsize=10, fontweight='bold')
ax6.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax6, label='Time (s)')

ax7 = fig.add_subplot(gs[2:4, 1])
scatter2 = ax7.scatter(M, A, c=t, cmap='plasma', s=3, alpha=0.6)
ax7.set_xlabel('M', fontsize=11)
ax7.set_ylabel('A', fontsize=11)
ax7.set_title('M-A Phase Plane', fontsize=10, fontweight='bold')
ax7.grid(True, alpha=0.3)
plt.colorbar(scatter2, ax=ax7, label='Time (s)')

# 统计摘要
ax8 = fig.add_subplot(gs[4:6, 1])
ax8.axis('off')
summary_text = f"""
BURST STATISTICS
{'='*40}

Peak E Activity: {E.max():.2f}
E Baseline: {E.min():.2f}
E Mean: {E.mean():.2f} ± {E.std():.2f}

M Peak: {M.max():.3f} (threshold modulation)
A Peak: {A.max():.3f} (adaptation strength)
R Depletion: {1.0-R.min():.1%}

Detected Bursts: {len(burst_starts)}
"""

if len(burst_starts) > 1:
    intervals = np.diff(burst_starts) * 10 * 1e-4
    summary_text += f"Burst Interval: {intervals.mean():.2f}s ± {intervals.std():.2f}s\n"
    summary_text += f"Frequency: {1/intervals.mean():.3f} Hz\n"

ax8.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

fig.suptitle('EPILEPTIC BURST DYNAMICS - Complete Analysis', fontsize=14, fontweight='bold')

# 确保输出目录存在
os.makedirs('outputs/stage1', exist_ok=True)
plt.savefig('outputs/stage1/final_epileptic_burst.png', dpi=300, bbox_inches='tight')
print("\n图已保存至: outputs/stage1/final_epileptic_burst.png")
