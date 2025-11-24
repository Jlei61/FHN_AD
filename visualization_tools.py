#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
神经群体模型 - 可视化工具

提供三类核心可视化：
1. 时间序列图：E, I, M, A, R, LFP的时间演化
2. 3D相空间轨迹：E-I-M空间的动力学轨迹
3. 相平面投影：关键变量的2D投影

作者：Lei Jiaxin
日期：2025-10-05
版本：V1.0
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, Optional, List


# ==============================================================================
# 全局绘图配置
# ==============================================================================

# 使用更好的字体和样式
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'


# ==============================================================================
# 1. 时间序列可视化
# ==============================================================================

def plot_timeseries(
    results: Dict[str, np.ndarray],
    node_indices: Optional[List[int]] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 10),
    show: bool = True
):
    """
    绘制所有状态变量的时间序列
    
    布局：6个子图垂直堆叠 [E, I, M, A, R, LFP]
    
    Args:
        results: 仿真结果字典，包含 't', 'E', 'I', 'M', 'A', 'R', 'LFP'
        node_indices: 要绘制的节点索引列表，None表示绘制所有节点
        save_path: 保存路径，None表示不保存
        figsize: 图表尺寸
        show: 是否显示图表
    
    示例:
        plot_timeseries(results, node_indices=[0, 10, 20])
    """
    t = results['t']
    
    # 确定要绘制的节点
    if node_indices is None:
        N = results['E'].shape[1]
        if N <= 5:
            node_indices = list(range(N))
        else:
            # 如果节点太多，选择代表性的几个
            node_indices = [0, N//4, N//2, 3*N//4, N-1]
    
    # 创建颜色映射
    colors = plt.cm.tab10(np.linspace(0, 1, len(node_indices)))
    
    fig, axes = plt.subplots(6, 1, figsize=figsize, sharex=True)
    
    variables = [
        ('E', 'Excitatory Activity', 'red'),
        ('I', 'Inhibitory Activity', 'blue'),
        ('M', 'Modulation Factor (K⁺)', 'green'),
        ('A', 'Adaptation Factor (Na⁺/K⁺ pump)', 'orange'),
        ('R', 'Resource Level (ATP/O₂)', 'purple'),
        ('LFP', 'Local Field Potential', 'black')
    ]
    
    for idx, (var_name, var_label, base_color) in enumerate(variables):
        ax = axes[idx]
        data = results[var_name]
        
        # 绘制每个选定节点的轨迹
        for i, node_idx in enumerate(node_indices):
            label = f'Node {node_idx}' if len(node_indices) > 1 else None
            ax.plot(t, data[:, node_idx], color=colors[i], 
                   alpha=0.8, label=label, linewidth=1.5)
        
        ax.set_ylabel(var_label, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim([t[0], t[-1]])
        
        # 只在第一个子图添加图例
        if idx == 0 and len(node_indices) > 1:
            ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
    
    # 设置x轴标签
    axes[-1].set_xlabel('Time (s)', fontweight='bold')
    
    # 添加总标题
    N_nodes = results['E'].shape[1]
    title = f'Neural Mass Model Time Series'
    if N_nodes == 1:
        title += ' (Single Node)'
    else:
        title += f' ({N_nodes} Nodes Network)'
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"时间序列图已保存至: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ==============================================================================
# 2. 3D相空间轨迹
# ==============================================================================

def plot_3d_trajectory(
    results: Dict[str, np.ndarray],
    node_idx: int = 0,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8),
    show: bool = True,
    elev: float = 20,
    azim: float = 45
):
    """
    绘制E-I-M三维相空间轨迹
    
    特征：
    - 轨迹用时间颜色编码
    - 标注初始点（绿色）和终点（红色）
    - 可旋转查看不同角度
    
    Args:
        results: 仿真结果字典
        node_idx: 要绘制的节点索引
        save_path: 保存路径
        figsize: 图表尺寸
        show: 是否显示
        elev: 仰角（度）
        azim: 方位角（度）
    
    示例:
        plot_3d_trajectory(results, node_idx=0)
    """
    E = results['E'][:, node_idx]
    I = results['I'][:, node_idx]
    M = results['M'][:, node_idx]
    t = results['t']
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # 用时间作为颜色编码
    colors = cm.viridis(np.linspace(0, 1, len(t)))
    
    # 绘制轨迹（分段绘制以实现颜色渐变）
    for i in range(len(t) - 1):
        ax.plot(E[i:i+2], I[i:i+2], M[i:i+2], 
               color=colors[i], alpha=0.6, linewidth=1.5)
    
    # 标注初始点和终点
    ax.scatter(E[0], I[0], M[0], color='green', s=200, 
              marker='o', edgecolors='black', linewidths=2,
              label='Start', zorder=10)
    ax.scatter(E[-1], I[-1], M[-1], color='red', s=200, 
              marker='s', edgecolors='black', linewidths=2,
              label='End', zorder=10)
    
    # 设置标签
    ax.set_xlabel('E (Excitatory)', fontweight='bold', labelpad=10)
    ax.set_ylabel('I (Inhibitory)', fontweight='bold', labelpad=10)
    ax.set_zlabel('M (Modulation)', fontweight='bold', labelpad=10)
    
    # 设置视角
    ax.view_init(elev=elev, azim=azim)
    
    # 添加颜色条
    sm = cm.ScalarMappable(cmap=cm.viridis, 
                           norm=plt.Normalize(vmin=t[0], vmax=t[-1]))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.1, shrink=0.8)
    cbar.set_label('Time (s)', fontweight='bold')
    
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax.set_title(f'E-I-M Phase Space Trajectory (Node {node_idx})', 
                fontweight='bold', pad=20)
    
    # 添加网格
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"3D轨迹图已保存至: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ==============================================================================
# 3. 相平面投影
# ==============================================================================

def plot_phase_planes(
    results: Dict[str, np.ndarray],
    node_idx: int = 0,
    save_path: Optional[str] = None,
    figsize: tuple = (15, 5),
    show: bool = True
):
    """
    绘制关键变量的2D相平面投影
    
    三个子图：
    1. E-M平面（鞍结分岔可视化）
    2. M-A平面（慢变量动力学）
    3. E-I平面（快速振荡）
    
    Args:
        results: 仿真结果字典
        node_idx: 节点索引
        save_path: 保存路径
        figsize: 图表尺寸
        show: 是否显示
    """
    E = results['E'][:, node_idx]
    I = results['I'][:, node_idx]
    M = results['M'][:, node_idx]
    A = results['A'][:, node_idx]
    t = results['t']
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # 时间颜色编码
    colors = cm.plasma(np.linspace(0, 1, len(t)))
    
    # 子图1：E-M平面
    ax = axes[0]
    for i in range(len(t) - 1):
        ax.plot(E[i:i+2], M[i:i+2], color=colors[i], alpha=0.6, linewidth=1.5)
    ax.scatter(E[0], M[0], color='green', s=100, marker='o', 
              edgecolors='black', linewidths=2, zorder=10, label='Start')
    ax.scatter(E[-1], M[-1], color='red', s=100, marker='s', 
              edgecolors='black', linewidths=2, zorder=10, label='End')
    ax.set_xlabel('E (Excitatory)', fontweight='bold')
    ax.set_ylabel('M (Modulation)', fontweight='bold')
    ax.set_title('E-M Phase Plane\n(Saddle-Node Bifurcation)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 子图2：M-A平面
    ax = axes[1]
    for i in range(len(t) - 1):
        ax.plot(M[i:i+2], A[i:i+2], color=colors[i], alpha=0.6, linewidth=1.5)
    ax.scatter(M[0], A[0], color='green', s=100, marker='o', 
              edgecolors='black', linewidths=2, zorder=10, label='Start')
    ax.scatter(M[-1], A[-1], color='red', s=100, marker='s', 
              edgecolors='black', linewidths=2, zorder=10, label='End')
    ax.set_xlabel('M (Modulation)', fontweight='bold')
    ax.set_ylabel('A (Adaptation)', fontweight='bold')
    ax.set_title('M-A Phase Plane\n(Slow Dynamics)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 子图3：E-I平面
    ax = axes[2]
    for i in range(len(t) - 1):
        ax.plot(E[i:i+2], I[i:i+2], color=colors[i], alpha=0.6, linewidth=1.5)
    ax.scatter(E[0], I[0], color='green', s=100, marker='o', 
              edgecolors='black', linewidths=2, zorder=10, label='Start')
    ax.scatter(E[-1], I[-1], color='red', s=100, marker='s', 
              edgecolors='black', linewidths=2, zorder=10, label='End')
    ax.set_xlabel('E (Excitatory)', fontweight='bold')
    ax.set_ylabel('I (Inhibitory)', fontweight='bold')
    ax.set_title('E-I Phase Plane\n(Fast Oscillations)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 添加总标题
    fig.suptitle(f'Phase Plane Projections (Node {node_idx})', 
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"相平面图已保存至: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ==============================================================================
# 4. 网络活动热图
# ==============================================================================

def plot_network_heatmap(
    results: Dict[str, np.ndarray],
    time_idx: Optional[int] = None,
    time_value: Optional[float] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 8),
    show: bool = True
):
    """
    绘制特定时刻的网络活动热图
    
    显示所有节点的5个变量在某一时刻的值
    
    Args:
        results: 仿真结果字典
        time_idx: 时间索引（与time_value二选一）
        time_value: 时间值（秒），会自动找最接近的时间点
        save_path: 保存路径
        figsize: 图表尺寸
        show: 是否显示
    
    示例:
        plot_network_heatmap(results, time_value=5.0)
    """
    t = results['t']
    
    # 确定时间索引
    if time_value is not None:
        time_idx = np.argmin(np.abs(t - time_value))
    elif time_idx is None:
        time_idx = len(t) // 2  # 默认中间时刻
    
    actual_time = t[time_idx]
    
    # 提取该时刻的数据
    E = results['E'][time_idx, :]
    I = results['I'][time_idx, :]
    M = results['M'][time_idx, :]
    A = results['A'][time_idx, :]
    R = results['R'][time_idx, :]
    
    N = len(E)
    
    fig, axes = plt.subplots(5, 1, figsize=figsize, sharex=True)
    
    variables = [
        (E, 'E (Excitatory)', 'Reds'),
        (I, 'I (Inhibitory)', 'Blues'),
        (M, 'M (Modulation)', 'Greens'),
        (A, 'A (Adaptation)', 'Oranges'),
        (R, 'R (Resource)', 'Purples')
    ]
    
    for idx, (data, label, cmap) in enumerate(variables):
        ax = axes[idx]
        
        # 绘制热图
        im = ax.imshow(data.reshape(1, -1), aspect='auto', 
                       cmap=cmap, interpolation='nearest')
        
        ax.set_ylabel(label, fontweight='bold')
        ax.set_yticks([])
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', 
                           pad=0.01, aspect=30)
        cbar.ax.tick_params(labelsize=8)
    
    # 设置x轴
    axes[-1].set_xlabel('Node Index', fontweight='bold')
    axes[-1].set_xlim([0, N-1])
    
    # 设置x轴刻度（如果节点太多，只显示部分）
    if N <= 50:
        axes[-1].set_xticks(np.arange(0, N, max(1, N//10)))
    else:
        axes[-1].set_xticks(np.linspace(0, N-1, 11).astype(int))
    
    # 添加总标题
    fig.suptitle(f'Network Activity at t = {actual_time:.2f} s', 
                fontsize=14, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"网络热图已保存至: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ==============================================================================
# 5. 传播序列可视化
# ==============================================================================

def plot_propagation_sequence(
    results: Dict[str, np.ndarray],
    variable: str = 'E',
    threshold: float = 0.5,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
    show: bool = True
):
    """
    绘制癫痫活动的传播序列
    
    自动检测每个节点首次超过阈值的时间，绘制传播顺序
    
    Args:
        results: 仿真结果字典
        variable: 用于检测的变量名（'E', 'I', 'M'等）
        threshold: 激活阈值
        save_path: 保存路径
        figsize: 图表尺寸
        show: 是否显示
    """
    t = results['t']
    data = results[variable]
    N = data.shape[1]
    
    # 检测每个节点的激活时间
    activation_times = np.full(N, np.nan)
    
    for i in range(N):
        idx = np.where(data[:, i] > threshold)[0]
        if len(idx) > 0:
            activation_times[i] = t[idx[0]]
    
    # 统计激活的节点数
    activated_nodes = np.sum(~np.isnan(activation_times))
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, 
                                    gridspec_kw={'height_ratios': [2, 1]})
    
    # 子图1：节点索引 vs 激活时间
    valid_nodes = ~np.isnan(activation_times)
    node_indices = np.arange(N)[valid_nodes]
    valid_times = activation_times[valid_nodes]
    
    scatter = ax1.scatter(valid_times, node_indices, 
                         c=valid_times, cmap='viridis', 
                         s=50, alpha=0.7, edgecolors='black', linewidths=0.5)
    
    ax1.set_xlabel('Activation Time (s)', fontweight='bold')
    ax1.set_ylabel('Node Index', fontweight='bold')
    ax1.set_title(f'Propagation Sequence ({variable} > {threshold})', 
                 fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([t[0], t[-1]])
    ax1.set_ylim([-1, N])
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax1, pad=0.01)
    cbar.set_label('Activation Time (s)', fontweight='bold')
    
    # 子图2：激活节点累计数量
    sorted_times = np.sort(valid_times)
    cumulative_count = np.arange(1, len(sorted_times) + 1)
    
    ax2.plot(sorted_times, cumulative_count, 'b-', linewidth=2)
    ax2.fill_between(sorted_times, 0, cumulative_count, alpha=0.3)
    ax2.set_xlabel('Time (s)', fontweight='bold')
    ax2.set_ylabel('Cumulative\nActivated Nodes', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([t[0], t[-1]])
    ax2.set_ylim([0, activated_nodes * 1.1])
    
    # 添加统计信息
    stats_text = f'Activated: {activated_nodes}/{N} nodes ({activated_nodes/N*100:.1f}%)'
    ax2.text(0.02, 0.95, stats_text, transform=ax2.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"传播序列图已保存至: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ==============================================================================
# 主程序：演示
# ==============================================================================

if __name__ == "__main__":
    # 生成测试数据
    from neural_mass_model import NeuralMassModel, get_default_params
    
    print("=" * 70)
    print("可视化工具 - 演示")
    print("=" * 70)
    
    # 单节点病理态
    print("\n生成单节点病理态仿真数据...")
    params = get_default_params()
    params['G'] = 0.4
    params['k_M'] = 3.0
    
    model = NeuralMassModel(N_nodes=1, params=params, random_seed=42)
    results = model.simulate(T_total=20.0, dt=1e-4, save_interval=10, 
                            show_progress=False)
    
    # 测试所有可视化函数
    print("\n[1/4] 时间序列图...")
    plot_timeseries(results, save_path='outputs/stage1/test_timeseries.png', show=False)
    
    print("[2/4] 3D轨迹图...")
    plot_3d_trajectory(results, save_path='outputs/stage1/test_trajectory_3d.png', show=False)
    
    print("[3/4] 相平面图...")
    plot_phase_planes(results, save_path='outputs/stage1/test_phase_planes.png', show=False)
    
    # 网络热图（需要多节点数据）
    print("\n生成10节点网络仿真数据...")
    SC_10 = np.random.rand(10, 10) * 0.1
    SC_10 = (SC_10 + SC_10.T) / 2  # 对称化
    np.fill_diagonal(SC_10, 0)
    
    model_net = NeuralMassModel(N_nodes=10, SC=SC_10, params=params, random_seed=42)
    results_net = model_net.simulate(T_total=10.0, dt=1e-4, save_interval=10, 
                                     show_progress=False)
    
    print("[4/4] 网络热图...")
    plot_network_heatmap(results_net, time_value=5.0, 
                        save_path='outputs/stage1/test_network_heatmap.png', show=False)
    
    print("\n" + "=" * 70)
    print("所有可视化测试完成！图表已保存至 outputs/stage1/")
    print("=" * 70)
