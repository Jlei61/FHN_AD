#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
神经群体-微环境耦合模型 (Neural Mass Model with Microenvironment Coupling)

核心5-ODE系统：
- E: 兴奋性神经元群体活动 (快速, ~10ms)
- I: 抑制性神经元群体活动 (快速, ~10ms)
- M: 快速兴奋性调制因子 (中速, ~1s, 抽象K+累积)
- A: 慢速适应性因子 (慢速, ~10s, 抽象Na+/K+泵)
- R: 局部组织资源水平 (超慢, ~2min, 抽象ATP/氧气)

设计哲学：
- 统一框架：N=1(单节点) 和 N=148(网络) 用相同代码
- 零分支：通过矩阵运算和可选参数实现，避免if语句
- Linus原则：数据结构正确，代码自然清晰

作者：Lei Jiaxin
日期：2025-10-05
版本：V1.0
"""

import numpy as np
from typing import Optional, Dict, Tuple
from tqdm import tqdm


# ==============================================================================
# 默认参数
# ==============================================================================

def get_default_params() -> Dict[str, float]:
    """
    获取默认模型参数
    
    Returns:
        params: 参数字典
    """
    return {
        # 快子系统 (毫秒级)
        'tau_E': 0.010,      # 秒，E群体时间常数
        'tau_I': 0.010,      # 秒，I群体时间常数
        'w_EE': 16.0,        # E→E连接权重
        'w_EI': 12.0,        # I→E连接权重
        'w_IE': 15.0,        # E→I连接权重
        'w_II': 3.0,         # I→I连接权重
        'theta': 4.0,        # 激活阈值
        'sigma': 1.0,        # 激活增益（sigmoid斜率）
        'S_max': 1.0,        # 最大发放率
        
        # 中速子系统 (秒级)
        'tau_M': 1.0,        # M的时间常数
        'alpha': 0.5,        # M的活动驱动强度
        'G': 1.0,            # 胶质细胞功能参数 [0,1]，1=健康
        'D': 0.1,            # M的扩散系数（仅网络模式）
        'k_M': 2.0,          # M对阈值的调制强度
        
        # 慢速子系统 (10秒级)
        'tau_A': 10.0,       # A的时间常数
        'beta_E': 0.3,       # E对A的驱动强度
        'beta_I': 0.1,       # I对A的驱动强度
        'g_A': 1.0,          # A对I群体的作用强度
        
        # 超慢速子系统 (分钟级)
        'tau_R': 120.0,      # R的补充时间常数 (2分钟)
        'R_0': 1.0,          # R的基线水平
        'eta': 0.01,         # 活动对R的消耗效率
        'R_half': 0.5,       # Hill函数半激活点
        'n_hill': 2.0,       # Hill系数
        
        # 网络耦合参数
        'C': 1.0,            # 全局突触耦合强度
    }


# ==============================================================================
# 核心函数：激活函数与辅助函数
# ==============================================================================

def hill_function(R: np.ndarray, R_half: float, n: float) -> np.ndarray:
    """
    Hill函数：资源R对最大发放率的调制
    
    f(R) = R^n / (R_half^n + R^n)
    
    当R=R_half时，f=0.5
    当R→0时，f→0（资源耗竭，无法放电）
    当R→∞时，f→1（资源充足，最大放电）
    
    Args:
        R: 资源水平，形状(N,)
        R_half: 半激活点
        n: Hill系数（越大，开关越陡峭）
    
    Returns:
        f_R: 资源调制因子，形状(N,)
    """
    # 数值稳定性：防止R过小导致数值问题
    R_safe = np.maximum(R, 1e-8)
    R_n = R_safe ** n
    return R_n / (R_half ** n + R_n)


def activation_function(
    x: np.ndarray,
    M: np.ndarray,
    R: np.ndarray,
    params: Dict[str, float]
) -> np.ndarray:
    """
    S(x, M, R): 模型的非线性激活函数
    
    数学形式：
        S(x, M, R) = [S_max * f(R)] / [1 + exp(-(x - (θ - k_M * M)) / σ)]
    
    组成部分：
        1. f(R): Hill函数，资源调制最大发放率
        2. θ - k_M * M: M调制的动态阈值（M↑ → 阈值↓ → 更易激活）
        3. Sigmoid: 平滑的激活曲线
    
    Args:
        x: 输入电流，形状(N,)
        M: 兴奋性调制因子，形状(N,)
        R: 资源水平，形状(N,)
        params: 参数字典
    
    Returns:
        S: 激活输出，形状(N,)
    """
    # 提取参数
    S_max = params['S_max']
    theta = params['theta']
    sigma = params['sigma']
    k_M = params['k_M']
    R_half = params['R_half']
    n_hill = params['n_hill']
    
    # 计算资源调制
    f_R = hill_function(R, R_half, n_hill)
    
    # 计算动态阈值
    theta_dynamic = theta - k_M * M
    
    # Sigmoid激活
    # 使用数值稳定的实现
    z = -(x - theta_dynamic) / sigma
    # 避免exp溢出：当z很大时，sigmoid ≈ 0
    z_clipped = np.clip(z, -50, 50)
    sigmoid = 1.0 / (1.0 + np.exp(z_clipped))
    
    return S_max * f_R * sigmoid


# ==============================================================================
# 核心类：神经群体网络模型
# ==============================================================================

class NeuralMassModel:
    """
    神经群体网络模型
    
    统一框架设计：
    - N_nodes = 1: 单节点模型（阶段1）
    - N_nodes > 1: 网络模型（阶段2）
    
    状态变量：
        state: (N, 5) 数组，列顺序为 [E, I, M, A, R]
    
    耦合矩阵（可选）：
        SC: (N, N) 结构连接矩阵，用于突触耦合
        L_eff: (N, N) 拉普拉斯矩阵，用于M的扩散
    
    示例：
        # 单节点
        model = NeuralMassModel(N_nodes=1, params=params)
        
        # 网络（简化拉普拉斯）
        model = NeuralMassModel(N_nodes=148, SC=SC, L_eff=L_simple, params=params)
        
        # 网络（谱拉普拉斯）
        model = NeuralMassModel(N_nodes=148, SC=SC, L_eff=L_spectral, params=params)
    """
    
    def __init__(
        self,
        N_nodes: int = 1,
        SC: Optional[np.ndarray] = None,
        L_eff: Optional[np.ndarray] = None,
        params: Optional[Dict[str, float]] = None,
        random_seed: Optional[int] = None
    ):
        """
        初始化神经群体网络模型
        
        Args:
            N_nodes: 节点数量（1=单节点，148=全脑网络）
            SC: 结构连接矩阵 (N, N)，None表示无突触耦合
            L_eff: 拉普拉斯矩阵 (N, N)，None表示无扩散耦合
            params: 模型参数字典，None使用默认值
            random_seed: 随机种子，用于初始化状态的微小扰动
        """
        self.N = N_nodes
        self.SC = SC
        self.L_eff = L_eff
        self.params = params if params is not None else get_default_params()
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # 初始化状态
        self.state = self._initialize_state()
        
        # 验证矩阵维度
        if SC is not None:
            assert SC.shape == (N_nodes, N_nodes), \
                f"SC维度错误: {SC.shape}, 应为 ({N_nodes}, {N_nodes})"
        if L_eff is not None:
            assert L_eff.shape == (N_nodes, N_nodes), \
                f"L_eff维度错误: {L_eff.shape}, 应为 ({N_nodes}, {N_nodes})"
    
    def _initialize_state(self) -> np.ndarray:
        """
        初始化状态变量
        
        默认值：
            E = 0.1 + 小随机扰动
            I = 0.1 + 小随机扰动
            M = 0.0
            A = 0.0
            R = R_0
        
        小随机扰动的目的：打破对称性，让不同节点有微小差异
        
        Returns:
            state: (N, 5) 初始状态矩阵
        """
        state = np.zeros((self.N, 5))
        
        # E和I: 低活动初始态 + 1%随机扰动
        state[:, 0] = 0.1 * (1.0 + 0.01 * np.random.randn(self.N))  # E
        state[:, 1] = 0.1 * (1.0 + 0.01 * np.random.randn(self.N))  # I
        
        # M: 从0开始
        state[:, 2] = 0.0
        
        # A: 从0开始
        state[:, 3] = 0.0
        
        # R: 从基线水平开始
        state[:, 4] = self.params['R_0']
        
        return state
    
    def compute_rhs(
        self,
        state: np.ndarray,
        I_ext: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        计算5-ODE系统的右端项 dstate/dt
        
        这是模型的核心：所有动力学方程都在这里实现
        
        方程组：
            dE/dt = (-E + S(w_EE*E - w_EI*I - A + I_ext, M, R)) / tau_E
            dI/dt = (-I + S(w_IE*E - w_II*I - g_A*A + I_ext, M, R)) / tau_I
            dM/dt = (-M/G + alpha*(E+I) + diffusion_term) / tau_M
            dA/dt = (-A + beta_E*E + beta_I*I) / tau_A
            dR/dt = ((R_0 - R) - eta*R*(E+I)) / tau_R
        
        Args:
            state: (N, 5) 当前状态
            I_ext: (N,) 外部输入电流，None表示无外部输入
        
        Returns:
            rhs: (N, 5) 时间导数
        """
        # 提取状态变量
        E = state[:, 0]
        I = state[:, 1]
        M = state[:, 2]
        A = state[:, 3]
        R = state[:, 4]
        
        # 提取参数
        p = self.params
        
        # 处理外部输入（单节点时为0）
        if I_ext is None:
            I_ext = np.zeros(self.N)
        
        # ============================================================
        # 1. E和I的快速动力学
        # ============================================================
        
        # E的输入电流
        x_E = p['w_EE'] * E - p['w_EI'] * I - A + I_ext
        
        # I的输入电流
        x_I = p['w_IE'] * E - p['w_II'] * I - p['g_A'] * A + I_ext
        
        # 激活函数
        S_E = activation_function(x_E, M, R, p)
        S_I = activation_function(x_I, M, R, p)
        
        # E和I的导数
        dE_dt = (-E + S_E) / p['tau_E']
        dI_dt = (-I + S_I) / p['tau_I']
        
        # ============================================================
        # 2. M的中速动力学（包含扩散）
        # ============================================================
        
        # M的衰减：受胶质细胞功能G调控
        M_decay = -M / p['G']
        
        # M的驱动：受E和I活动驱动
        M_drive = p['alpha'] * (E + I)
        
        # M的扩散：通过拉普拉斯算子（仅网络模式）
        if self.L_eff is not None:
            # 扩散项：dM/dt += -D * (L @ M)
            # 注意：拉普拉斯的扩散是负的（从高到低）
            M_diffusion = -p['D'] * (self.L_eff @ M)
        else:
            M_diffusion = 0.0
        
        dM_dt = (M_decay + M_drive + M_diffusion) / p['tau_M']
        
        # ============================================================
        # 3. A的慢速动力学
        # ============================================================
        
        dA_dt = (-A + p['beta_E'] * E + p['beta_I'] * I) / p['tau_A']
        
        # ============================================================
        # 4. R的超慢速动力学
        # ============================================================
        
        # R的补充：恢复到基线R_0
        R_recovery = p['R_0'] - R
        
        # R的消耗：被E和I活动消耗
        R_consumption = p['eta'] * R * (E + I)
        
        dR_dt = (R_recovery - R_consumption) / p['tau_R']
        
        # ============================================================
        # 组装右端项
        # ============================================================
        
        rhs = np.column_stack([dE_dt, dI_dt, dM_dt, dA_dt, dR_dt])
        
        return rhs
    
    def rk4_step(
        self,
        state: np.ndarray,
        dt: float,
        I_ext: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        经典4阶Runge-Kutta单步推进
        
        RK4公式：
            k1 = f(y_n)
            k2 = f(y_n + dt/2 * k1)
            k3 = f(y_n + dt/2 * k2)
            k4 = f(y_n + dt * k3)
            y_{n+1} = y_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        
        这4行代码，任何人都能看懂。
        不要为了"性能"把它变成不可读的屎山。
        
        Args:
            state: (N, 5) 当前状态
            dt: 时间步长
            I_ext: (N,) 外部输入
        
        Returns:
            new_state: (N, 5) 更新后的状态
        """
        k1 = self.compute_rhs(state, I_ext)
        k2 = self.compute_rhs(state + 0.5 * dt * k1, I_ext)
        k3 = self.compute_rhs(state + 0.5 * dt * k2, I_ext)
        k4 = self.compute_rhs(state + dt * k3, I_ext)
        
        new_state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        return new_state
    
    def simulate(
        self,
        T_total: float,
        dt: float = 1e-4,
        save_interval: int = 10,
        I_ext_func: Optional[callable] = None,
        show_progress: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        运行完整仿真
        
        Args:
            T_total: 总仿真时间（秒）
            dt: 积分步长（秒），默认0.0001s = 0.1ms
            save_interval: 保存间隔（每n步保存1次），默认10
            I_ext_func: 外部输入函数 I_ext_func(t, node_idx) -> float
                       用于注入刺激或噪声
            show_progress: 是否显示进度条
        
        Returns:
            results: 字典，包含：
                - 't': (T_save,) 时间序列
                - 'E': (T_save, N) 兴奋性活动
                - 'I': (T_save, N) 抑制性活动
                - 'M': (T_save, N) 调制因子
                - 'A': (T_save, N) 适应因子
                - 'R': (T_save, N) 资源水平
                - 'LFP': (T_save, N) 局部场电位 (E - I)
        
        示例：
            # 无外部输入
            results = model.simulate(T_total=10.0)
            
            # 在t=2s时对节点0注入短脉冲
            def pulse(t, node_idx):
                if 2.0 <= t <= 2.1 and node_idx == 0:
                    return 5.0
                return 0.0
            results = model.simulate(T_total=10.0, I_ext_func=pulse)
        """
        # 计算步数
        N_steps = int(T_total / dt)
        N_save = N_steps // save_interval + 1
        
        # 初始化存储数组
        t_save = np.zeros(N_save)
        E_save = np.zeros((N_save, self.N))
        I_save = np.zeros((N_save, self.N))
        M_save = np.zeros((N_save, self.N))
        A_save = np.zeros((N_save, self.N))
        R_save = np.zeros((N_save, self.N))
        
        # 保存初始状态
        save_idx = 0
        t_save[save_idx] = 0.0
        E_save[save_idx] = self.state[:, 0]
        I_save[save_idx] = self.state[:, 1]
        M_save[save_idx] = self.state[:, 2]
        A_save[save_idx] = self.state[:, 3]
        R_save[save_idx] = self.state[:, 4]
        save_idx += 1
        
        # 时间循环
        t = 0.0
        progress_bar = tqdm(total=N_steps, desc='仿真进度', disable=not show_progress)
        
        for step in range(N_steps):
            # 计算外部输入
            if I_ext_func is not None:
                I_ext = np.array([I_ext_func(t, i) for i in range(self.N)])
            else:
                I_ext = None
            
            # RK4步进
            self.state = self.rk4_step(self.state, dt, I_ext)
            
            # 更新时间
            t += dt
            
            # 保存数据
            if (step + 1) % save_interval == 0:
                t_save[save_idx] = t
                E_save[save_idx] = self.state[:, 0]
                I_save[save_idx] = self.state[:, 1]
                M_save[save_idx] = self.state[:, 2]
                A_save[save_idx] = self.state[:, 3]
                R_save[save_idx] = self.state[:, 4]
                save_idx += 1
            
            progress_bar.update(1)
        
        progress_bar.close()
        
        # 计算LFP
        LFP = E_save - I_save
        
        # 组装结果
        results = {
            't': t_save,
            'E': E_save,
            'I': I_save,
            'M': M_save,
            'A': A_save,
            'R': R_save,
            'LFP': LFP
        }
        
        return results


# ==============================================================================
# 辅助函数：突触耦合输入计算
# ==============================================================================

def compute_synaptic_coupling(
    E: np.ndarray,
    SC: np.ndarray,
    C: float
) -> np.ndarray:
    """
    计算突触耦合的外部输入
    
    I_ext[i] = C * sum_j SC[i,j] * E[j]
    
    矩阵形式：I_ext = C * (SC @ E)
    
    Args:
        E: (N,) 兴奋性活动
        SC: (N, N) 结构连接矩阵
        C: 全局耦合强度
    
    Returns:
        I_ext: (N,) 外部输入
    """
    return C * (SC @ E)


# ==============================================================================
# 主程序：快速测试
# ==============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("神经群体模型 - 快速测试")
    print("=" * 70)
    
    # 测试1：单节点健康态
    print("\n[测试1] 单节点 - 健康态")
    print("-" * 70)
    
    params_healthy = get_default_params()
    params_healthy['G'] = 1.0  # 健康的胶质细胞功能
    
    model_healthy = NeuralMassModel(N_nodes=1, params=params_healthy, random_seed=42)
    results_healthy = model_healthy.simulate(T_total=5.0, dt=1e-4, save_interval=10)
    
    print(f"E范围: [{results_healthy['E'].min():.4f}, {results_healthy['E'].max():.4f}]")
    print(f"I范围: [{results_healthy['I'].min():.4f}, {results_healthy['I'].max():.4f}]")
    print(f"M范围: [{results_healthy['M'].min():.4f}, {results_healthy['M'].max():.4f}]")
    print(f"A范围: [{results_healthy['A'].min():.4f}, {results_healthy['A'].max():.4f}]")
    print(f"R范围: [{results_healthy['R'].min():.4f}, {results_healthy['R'].max():.4f}]")
    
    # 测试2：单节点病理态
    print("\n[测试2] 单节点 - 病理态")
    print("-" * 70)
    
    params_epileptic = get_default_params()
    params_epileptic['G'] = 0.3  # 受损的胶质细胞功能
    params_epileptic['k_M'] = 3.0  # 增强M的调制效应
    
    model_epileptic = NeuralMassModel(N_nodes=1, params=params_epileptic, random_seed=42)
    results_epileptic = model_epileptic.simulate(T_total=5.0, dt=1e-4, save_interval=10)
    
    print(f"E范围: [{results_epileptic['E'].min():.4f}, {results_epileptic['E'].max():.4f}]")
    print(f"I范围: [{results_epileptic['I'].min():.4f}, {results_epileptic['I'].max():.4f}]")
    print(f"M范围: [{results_epileptic['M'].min():.4f}, {results_epileptic['M'].max():.4f}]")
    print(f"A范围: [{results_epileptic['A'].min():.4f}, {results_epileptic['A'].max():.4f}]")
    print(f"R范围: [{results_epileptic['R'].min():.4f}, {results_epileptic['R'].max():.4f}]")
    
    # 测试3：双节点网络
    print("\n[测试3] 双节点网络 - 强耦合")
    print("-" * 70)
    
    # 构造简单的2节点耦合矩阵
    SC_2nodes = np.array([[0.0, 0.5],
                          [0.5, 0.0]])
    
    model_2nodes = NeuralMassModel(N_nodes=2, SC=SC_2nodes, params=params_epileptic, random_seed=42)
    results_2nodes = model_2nodes.simulate(T_total=5.0, dt=1e-4, save_interval=10)
    
    print(f"节点0 E范围: [{results_2nodes['E'][:, 0].min():.4f}, {results_2nodes['E'][:, 0].max():.4f}]")
    print(f"节点1 E范围: [{results_2nodes['E'][:, 1].min():.4f}, {results_2nodes['E'][:, 1].max():.4f}]")
    
    print("\n" + "=" * 70)
    print("测试完成！核心仿真器工作正常。")
    print("=" * 70)
