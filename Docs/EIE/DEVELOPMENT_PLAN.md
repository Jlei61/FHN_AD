# 神经元-微环境耦合模型 V2.0 开发计划（更新版）

## 一、项目概述

### 1.1 科学目标
基于 `new_model_guild.md` V2.1 中的理论模型，开发一个耦合了局部微环境动力学的神经群体模型。

**最终目标：** 在包含148个脑区（Destrieux图谱）的全脑网络中，复现癫痫标志性电活动（LPD, GPD）的时空传播特性。

**分阶段策略：**
1. **阶段1（单节点）：** 研究单个脑区的内在兴奋性、分岔行为和产生癫痫样振荡的能力
2. **阶段2（网络）：** 研究通过突触和扩散耦合的全脑传播模式

### 1.2 核心设计原则

**数据结构优先 (Data Structure First)**
- 状态向量：`state[N, 5]` - **统一表示**，N=1（单节点）或N=148（网络）
- 连接矩阵：`SC[N, N]` (突触耦合，可选) + `L_eff[N, N]` (扩散，可选)
- 时间序列：`trajectory[T_save, N, 5]` (下采样保存)

**零分支设计 (Branch-Free)**
- 所有耦合计算通过矩阵乘法实现，禁止循环遍历邻居节点
- 单节点和网络用**同一套代码**，通过参数控制差异（SC=None → 单节点）
- 参数通过字典传递，避免运行时条件判断
- 激活函数和Hill函数是数学必须，不是"特殊情况"

**三层函数分解 (Three-Layer Decomposition)**
```
Layer 1: activation_function(x, M, R) - 非线性激活
Layer 2: compute_rhs(state, SC, L_eff) - ODE右端项（统一处理单节点和网络）
Layer 3: rk4_step(state, dt) - 时间推进
```

**向后兼容 (Backward Compatibility)**
- 不修改任何现有文件（FHN模型代码）
- 不改变 `fengling_SC.csv` 的格式
- 新代码使用 `neural_mass_` 前缀命名
- 阶段1的API在阶段2保持100%兼容

---

## 二、技术规格

### 2.1 数值方法
| 项目 | 规格 | 理由 |
|------|------|------|
| 积分器 | 经典4阶Runge-Kutta (RK4) | 模型有4个时间尺度，需要稳定的高阶方法 |
| 时间步长 | dt = 0.0001 秒 (100微秒) | 快子系统τ_E ≈ 10ms，需要 dt < τ/10 |
| 保存策略 | 每10步保存1次 (1ms间隔) | 避免内存爆炸，仍能捕捉最快的振荡 |
| 并行策略 | NumPy矢量化 + Numba JIT | 148节点规模不需要GPU，避免过度优化 |

### 2.2 性能估算
```
仿真时长：10秒
时间步数：10 / 0.0001 = 100,000 步
保存步数：100,000 / 10 = 10,000 步
内存占用：10,000 × 148 × 5 × 8字节 ≈ 59 MB
预期速度：~1-5分钟（单核Python + NumPy）
```

### 2.3 依赖包
```yaml
# conda环境: veeg
python: ">=3.8"
核心计算:
  - numpy: ">=1.20"
  - scipy: ">=1.7"
  - numba: ">=0.54"  # 可选，用于JIT加速
可视化:
  - matplotlib: ">=3.3"
  - seaborn: ">=0.11"  # 用于美化分岔图
分析工具:
  - pandas: ">=1.3"  # 用于参数扫描结果管理
```

---

## 三、模块设计

### 3.1 文件结构
```
FHN/
├── new_model_guild.md              # 理论模型文档（已有）
├── network_matrix.md               # 谱方法降维文档（已有）
├── fengling_SC.csv                 # 结构连接矩阵（已有）
├── freesurfer/fengling/            # FreeSurfer数据（已有）
│   ├── surf/                       # 皮层表面网格
│   └── label/                      # Destrieux图谱标注
├── DEVELOPMENT_PLAN.md             # 本文档
│
├── neural_mass_model.py            # [NEW] 核心仿真器（统一框架）
├── network_matrices.py             # [NEW] 网络矩阵计算（简化拉普拉斯）
├── geometric_preprocessing.py      # [NEW] 谱预处理（阶段2B）
├── laplacian_validation.py         # [NEW] 降维方法验证（阶段2B）
├── visualization_tools.py          # [NEW] 可视化工具
├── bifurcation_analysis.py         # [NEW] 参数分岔分析
│
├── test_single_node.py             # [NEW] 单节点测试
├── test_network_simple.py          # [NEW] 网络测试（简化拉普拉斯）
├── test_network_spectral.py        # [NEW] 网络测试（谱拉普拉斯）
└── demo_full_simulation.py         # [NEW] 完整演示脚本
```

### 3.2 模块职责

#### **模块1: network_matrices.py（阶段2A）**
**职责：** 加载SC矩阵，计算**简化的拉普拉斯算子**（从SC直接推导）

**核心函数：**
```python
def load_structural_connectivity(csv_path: str) -> np.ndarray:
    """
    加载结构连接矩阵
    
    Returns:
        SC : (N, N) ndarray，N=148（Destrieux图谱）
    """
    
def compute_simple_laplacian(SC: np.ndarray, normalized: bool = False) -> np.ndarray:
    """
    从SC矩阵直接计算简化拉普拉斯
    
    方法：
    1. 对称化：W = (SC + SC.T) / 2
    2. 度矩阵：D = diag(sum(W, axis=1))
    3. 拉普拉斯：
       - 非归一化: L = D - W
       - 归一化: L = I - D^(-1/2) @ W @ D^(-1/2)
    
    用途：M变量扩散项 dM/dt = ... - D * (L @ M)
    
    局限性：
    - 忽略了皮层几何的空间频率特性
    - 所有邻居节点等同对待
    - 不考虑实际距离和曲面拓扑
    """
    
def validate_structural_connectivity(SC: np.ndarray) -> dict:
    """
    验证SC矩阵属性
    
    检查项：
    - 对称性（Frobenius范数）
    - 稀疏性（非零元素比例）
    - 连通性（是否存在孤立节点）
    - 权重分布（均值、方差、范围）
    
    Returns:
        diagnostics : dict，包含所有诊断信息
    """
```

**数据结构设计：**
- SC矩阵：`(148, 148)` float64，保持原始DTI权重
- 简化拉普拉斯L_simple：`(148, 148)` float64，对称矩阵

---

#### **模块2: neural_mass_model_v2.py**
**职责：** 实现5-ODE模型的数值求解器

**核心类：**
```python
class NeuralMassNetwork:
    """
    神经群体网络模型
    
    状态变量 (N_nodes × 5):
        E: 兴奋性神经元活动
        I: 抑制性神经元活动
        M: 快速兴奋性调制因子（抽象K+累积）
        A: 慢速适应性因子（抽象Na+/K+泵）
        R: 资源水平（能量/氧气）
    """
    
    def __init__(self, SC_matrix: np.ndarray, params: dict):
        """
        初始化网络
        
        Parameters:
        -----------
        SC_matrix : (N, N) ndarray
            结构连接矩阵
        params : dict
            模型参数（见下方参数表）
        """
        self.N = SC_matrix.shape[0]
        self.SC = SC_matrix
        self.L = compute_laplacian_matrix(SC_matrix)
        self.params = params
        
        # 初始化状态
        self.state = self._initialize_state()
    
    def _initialize_state(self) -> np.ndarray:
        """
        初始化 (N, 5) 状态矩阵
        默认：E=0.1, I=0.1, M=0, A=0, R=R0
        可添加小随机扰动以打破对称性
        """
    
    def activation_function(self, x: np.ndarray, M: np.ndarray, R: np.ndarray) -> np.ndarray:
        """
        S(x, M, R) = [S_max * f(R)] / [1 + exp(-(x - (θ - k_M * M)) / σ)]
        
        其中 f(R) = R^n / (R_half^n + R^n) (Hill函数)
        
        Parameters:
        -----------
        x : (N,) array - 输入电流
        M : (N,) array - 调制因子
        R : (N,) array - 资源水平
        
        Returns:
        --------
        S : (N,) array - 激活输出
        """
    
    def compute_rhs(self, state: np.ndarray, I_ext: np.ndarray = None) -> np.ndarray:
        """
        计算5-ODE系统的右端项 dstate/dt
        
        Parameters:
        -----------
        state : (N, 5) array - 当前状态 [E, I, M, A, R]
        I_ext : (N,) array - 外部输入电流（默认为0）
        
        Returns:
        --------
        rhs : (N, 5) array - 时间导数
        
        方程实现：
        ---------
        # 提取状态变量
        E, I, M, A, R = state[:, 0], state[:, 1], ...
        
        # 计算激活函数输入
        x_E = w_EE*E - w_EI*I - A + I_ext
        x_I = w_IE*E - w_II*I - g_A*A + I_ext
        
        # 激活输出
        S_E = activation_function(x_E, M, R)
        S_I = activation_function(x_I, M, R)
        
        # ODE右端项
        dE_dt = (-E + S_E) / tau_E
        dI_dt = (-I + S_I) / tau_I
        dM_dt = (-M / gamma(G) + alpha*(E+I) + D*(L @ M)) / tau_M
        dA_dt = (-A + beta_E*E + beta_I*I) / tau_A
        dR_dt = ((R0 - R) - eta*R*(E+I)) / tau_R
        
        return np.column_stack([dE_dt, dI_dt, dM_dt, dA_dt, dR_dt])
        """
    
    def rk4_step(self, state: np.ndarray, dt: float, I_ext: np.ndarray = None) -> np.ndarray:
        """
        经典4阶Runge-Kutta单步推进
        
        k1 = f(y_n)
        k2 = f(y_n + dt/2 * k1)
        k3 = f(y_n + dt/2 * k2)
        k4 = f(y_n + dt * k3)
        y_{n+1} = y_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        """
    
    def simulate(self, 
                 T_total: float,
                 dt: float = 1e-4,
                 save_interval: int = 10,
                 I_ext_func: callable = None) -> dict:
        """
        运行完整仿真
        
        Parameters:
        -----------
        T_total : float
            总仿真时间（秒）
        dt : float
            积分步长（秒），默认0.0001
        save_interval : int
            保存间隔（每n步保存1次），默认10
        I_ext_func : callable
            外部输入函数 I_ext_func(t, node_idx) -> float
            用于注入刺激或噪声
        
        Returns:
        --------
        results : dict
            {
                't': (T_save,) 时间序列
                'E': (T_save, N) 兴奋性活动
                'I': (T_save, N) 抑制性活动
                'M': (T_save, N) 调制因子
                'A': (T_save, N) 适应因子
                'R': (T_save, N) 资源水平
                'LFP': (T_save, N) 局部场电位 (E - I)
            }
        """
```

**参数字典结构：**
```python
default_params = {
    # 快子系统
    'tau_E': 0.010,      # 秒，E群体时间常数
    'tau_I': 0.010,      # 秒，I群体时间常数
    'w_EE': 16.0,        # 无量纲，E→E连接权重
    'w_EI': 12.0,        # 无量纲，I→E连接权重
    'w_IE': 15.0,        # 无量纲，E→I连接权重
    'w_II': 3.0,         # 无量纲，I→I连接权重
    'theta': 4.0,        # 激活阈值
    'sigma': 1.0,        # 激活增益
    'S_max': 1.0,        # 最大发放率
    
    # 中速子系统
    'tau_M': 1.0,        # 秒，M的时间常数
    'alpha': 0.5,        # M的活动驱动强度
    'G': 1.0,            # 胶质细胞功能参数 [0, 1]
    'D': 0.1,            # M的扩散系数
    'k_M': 2.0,          # M对阈值的调制强度
    
    # 慢速子系统
    'tau_A': 10.0,       # 秒，A的时间常数
    'beta_E': 0.3,       # E对A的驱动强度
    'beta_I': 0.1,       # I对A的驱动强度
    'g_A': 1.0,          # A对I的作用强度
    
    # 超慢速子系统
    'tau_R': 60.0,       # 秒，R的补充时间常数
    'R_0': 1.0,          # R的基线水平
    'eta': 0.01,         # 活动对R的消耗效率
    'R_half': 0.5,       # Hill函数半激活点
    'n_hill': 2.0,       # Hill系数
}
```

---

#### **模块3: geometric_preprocessing.py（阶段2B）**
**职责：** 实现基于谱方法的几何降维预处理

**核心函数：**
```python
def precompute_geometric_bridge(
    freesurfer_subject_dir: str,
    atlas_name: str = "aparc.a2009s",
    num_modes: int = 200,
    use_surface: str = "pial"
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    通过谱方法，预计算从高分辨率几何到低分辨率脑区的"桥梁"矩阵
    
    完整实现步骤（参考 network_matrix.md）：
    
    步骤1：构建高分辨率图拉普拉斯
    ----------------------------------
    1.1 使用 mne.read_surface() 加载:
        - lh.pial, rh.pial（或lh.white, rh.white）
        - 获取顶点坐标 vertices (N_vertex, 3)
        - 获取面索引 faces (N_face, 3)
    
    1.2 构建距离加权的邻接矩阵:
        - 从faces提取边（edge）关系
        - 计算边长 d_ij = ||vertex_i - vertex_j||
        - 权重 w_ij = 1 / d_ij^2（距离越近影响越大）
        - 使用 scipy.sparse.csr_matrix 构建稀疏 A_vertex (N_vertex, N_vertex)
    
    1.3 计算拉普拉斯:
        - D = diag(A.sum(axis=1))
        - L_vertex = D - A_vertex（稀疏格式）
    
    步骤2：稀疏特征分解
    ----------------------------------
    2.1 使用 scipy.sparse.linalg.eigsh():
        - 求解 k=num_modes 个最小特征值/向量
        - which='SM'（Smallest Magnitude）
        - 注意：第一个特征值应≈0（常数模式）
    
    2.2 排序和归一化:
        - 按特征值升序排列
        - eigenmodes_psi: (N_vertex, K) 矩阵
        - eigenvalues: (K,) 向量
    
    步骤3：降维到脑区空间
    ----------------------------------
    3.1 使用 mne.read_labels_from_annot() 加载:
        - lh.aparc.a2009s.annot, rh.aparc.a2009s.annot
        - 获取每个顶点所属的脑区ID
    
    3.2 构建桥梁矩阵 Ψ (148, K):
        - 对每个脑区，找到属于该区的所有顶点
        - 对这些顶点的本征模值求平均
        - Ψ[region_idx, :] = mean(eigenmodes_psi[vertices_in_region, :], axis=0)
    
    3.3 计算有效拉普拉斯:
        - L_eff = Ψ @ diag(eigenvalues) @ Ψ.T
        - 形状: (148, 148)
        - 对称矩阵，对角占优
    
    Args:
        freesurfer_subject_dir: FreeSurfer主目录，例如 "freesurfer/fengling"
        atlas_name: 图谱名称，默认 "aparc.a2009s"（Destrieux）
        num_modes: 提取的本征模数量，推荐 200-500
        use_surface: "pial"（软脑膜）或 "white"（白质）
    
    Returns:
        Psi : (N_regions, K) - 桥梁矩阵，将本征模投影到脑区
        Lambda : (K,) - 特征值向量（已排序）
        region_names : List[str] - 脑区名称列表
        
    性能估算:
        - 稀疏特征分解：~10-30分钟（26万顶点，200模式）
        - 内存峰值：~8-16 GB
        - 建议：预计算后保存为 .npz 文件
    """
    pass


def compute_spectral_laplacian(Psi: np.ndarray, Lambda: np.ndarray) -> np.ndarray:
    """
    从桥梁矩阵计算有效拉普拉斯算子
    
    数学公式:
        L_eff = Ψ @ diag(Λ) @ Ψ^T
    
    物理意义:
        - Ψ将脑区活动投影到本征模空间
        - diag(Λ)对每个模式应用其衰减率
        - Ψ^T将结果投影回脑区空间
    
    Args:
        Psi : (N, K) 桥梁矩阵
        Lambda : (K,) 特征值
    
    Returns:
        L_eff : (N, N) 有效拉普拉斯矩阵
    """
    return Psi @ np.diag(Lambda) @ Psi.T


def save_geometric_preprocessing(
    save_path: str,
    Psi: np.ndarray,
    Lambda: np.ndarray,
    region_names: List[str],
    metadata: dict = None
):
    """
    保存预处理结果到磁盘
    
    Args:
        save_path: 保存路径，例如 "preprocessing_results.npz"
        Psi, Lambda, region_names: 预处理结果
        metadata: 额外信息（参数、时间戳等）
    """
    np.savez_compressed(
        save_path,
        Psi=Psi,
        Lambda=Lambda,
        region_names=region_names,
        metadata=metadata
    )


def load_geometric_preprocessing(load_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    从磁盘加载预处理结果
    
    Returns:
        Psi, Lambda, region_names
    """
    data = np.load(load_path, allow_pickle=True)
    return data['Psi'], data['Lambda'], data['region_names']
```

**依赖包：**
```python
# 核心依赖
import mne  # 读取FreeSurfer数据
import nibabel as nib  # 备用，读取NIfTI格式
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh  # 稀疏特征分解
```

**数据流：**
```
FreeSurfer数据 → L_vertex (26万×26万稀疏)
              ↓ eigsh
          (ψ, λ) 本征模和特征值
              ↓ 脑区平均
          Ψ (148×K) 桥梁矩阵
              ↓ Ψ @ diag(λ) @ Ψ^T
     L_eff (148×148) 谱拉普拉斯
```

---

#### **模块4: laplacian_validation.py（阶段2B）**
**职责：** 验证谱拉普拉斯相对于简化拉普拉斯的优越性

**核心函数：**
```python
def compare_laplacian_spectrum(
    L_simple: np.ndarray,
    L_spectral: np.ndarray,
    num_eigenvalues: int = 50
) -> dict:
    """
    对比两种拉普拉斯的谱特性
    
    分析内容:
    1. 特征值分布差异
    2. 特征向量的空间模式差异
    3. 条件数（数值稳定性指标）
    
    Returns:
        comparison : dict
            - 'eigenvalues_simple': 简化方法的特征值
            - 'eigenvalues_spectral': 谱方法的特征值
            - 'eigenvectors_simple': 前几个特征向量
            - 'eigenvectors_spectral': 前几个特征向量
            - 'condition_number': 条件数对比
    """
    
def simulate_diffusion_comparison(
    initial_state: np.ndarray,
    L_simple: np.ndarray,
    L_spectral: np.ndarray,
    diffusion_coeff: float,
    T_total: float,
    dt: float
) -> dict:
    """
    对比两种拉普拉斯在扩散方程中的行为
    
    方程: dM/dt = -D * L @ M
    初始条件: M(t=0) = initial_state（例如某个节点=1，其余=0）
    
    对比指标:
    1. 扩散速度：50%峰值扩散到多远
    2. 空间平滑性：梯度变化
    3. 稳态分布：t→∞时的解
    
    Returns:
        results : dict
            - 'trajectory_simple': (T, N) 简化方法的时间序列
            - 'trajectory_spectral': (T, N) 谱方法的时间序列
            - 'diff_metrics': 各种差异度量
    """

def full_network_simulation_comparison(
    SC: np.ndarray,
    L_simple: np.ndarray,
    L_spectral: np.ndarray,
    params: dict,
    T_total: float = 60.0,
    initial_perturbation_node: int = 0
) -> dict:
    """
    运行完整的5-ODE网络仿真，对比两种拉普拉斯的影响
    
    实验设计:
    1. 在节点0注入短暂的外部刺激
    2. 观察癫痫样活动的传播模式
    3. 对比：
       - 起始时间
       - 传播路径
       - 最终累及的节点数
       - 持续时间
    
    科学问题:
        "皮层几何的精细拓扑信息，对癫痫传播模式有多大影响？"
    
    Returns:
        comparison : dict
            - 'results_simple': 简化拉普拉斯的仿真结果
            - 'results_spectral': 谱拉普拉斯的仿真结果
            - 'propagation_analysis': 传播模式分析
    """

def visualize_laplacian_comparison(comparison_results: dict, save_dir: str):
    """
    生成验证报告的所有图表
    
    图表包括:
    1. 特征谱对比图（双对数坐标）
    2. 本征模空间模式对比（前6个模式）
    3. 扩散时间演化对比（动画或多帧）
    4. 全网络仿真的活动热图对比
    5. 传播速度的定量对比（条形图）
    
    输出:
        - laplacian_spectrum_comparison.png
        - eigenmodes_comparison.png
        - diffusion_evolution.mp4（或.gif）
        - network_propagation_comparison.png
        - quantitative_metrics.png
    """
```

**验证协议：**
```
协议1：纯扩散测试
------------------
目的：隔离扩散项的影响
方法：只保留 dM/dt = -D * L @ M，关闭E-I-A-R
初始条件：M[node_0] = 1.0, M[others] = 0
预期：谱方法应展现出空间频率依赖的衰减

协议2：小网络传播测试
------------------
目的：控制变量，简化分析
方法：只用10个高度连接的节点
观测：传播延迟、同步指数

协议3：全网络癫痫传播测试
------------------
目的：真实场景评估
方法：完整148节点仿真
观测：起始区vs远端区的活动差异
```

**决策标准：**
```python
# 如果差异很小（< 5%），使用简化拉普拉斯（计算效率）
# 如果差异显著（> 20%），且影响科学结论，使用谱拉普拉斯
def make_recommendation(comparison_results: dict) -> str:
    """
    基于验证结果，给出方法选择建议
    
    Returns:
        recommendation : str
            - "USE_SIMPLE": 简化方法已足够
            - "USE_SPECTRAL": 必须使用谱方法
            - "DEPENDS_ON_QUESTION": 取决于具体研究问题
    """
```

---

#### **模块5: visualization_tools.py**
**职责：** 生成三类标准可视化图表

**核心函数：**
```python
def plot_timeseries(results: dict, node_indices: list = None, save_path: str = None):
    """
    图1：时间序列 + LFP
    
    布局：6个子图垂直堆叠
    - 子图1: E(t) - 选中的几个节点（例如3-5个代表性节点）
    - 子图2: I(t)
    - 子图3: M(t)
    - 子图4: A(t)
    - 子图5: R(t)
    - 子图6: LFP(t) = E(t) - I(t)
    
    X轴：时间（秒）
    Y轴：各变量的幅度（添加单位标签）
    
    设计要点：
    - 使用不同颜色区分节点
    - 添加网格线便于读数
    - 标注关键事件（如癫痫起始/终止时刻）
    """

def plot_3d_trajectory(results: dict, node_idx: int = 0, save_path: str = None):
    """
    图2：E-I-M 3D相空间轨迹
    
    - 3D散点图 + 连线
    - 用颜色编码时间（colorbar表示时间进程）
    - 标注初始点（绿色大圆点）和终点（红色大圆点）
    - 如果存在极限环，应该能看到闭合轨道
    
    技术细节：
    - 使用 matplotlib 的 Axes3D
    - 可以添加吸引子的投影到三个坐标平面
    """

def plot_network_activity_map(results: dict, time_idx: int, save_path: str = None):
    """
    图3：网络活动空间分布（热图）
    
    - 在特定时刻，展示所有节点的活动水平
    - 可以用脑区索引作为X轴（如果有区域标签更好）
    - 5个热图（E, I, M, A, R）并排或垂直堆叠
    - 用于观察癫痫活动的空间传播模式
    """

def create_animation(results: dict, save_path: str = None):
    """
    [可选] 动画：网络活动随时间演化
    
    - 使用 matplotlib.animation
    - 每一帧显示当前时刻的网络状态
    - 需要下采样以控制文件大小（例如每100ms一帧）
    """
```

---

#### **模块4: bifurcation_analysis.py**
**职责：** 参数分岔分析（独立的可执行脚本）

**核心功能：**
```python
def single_parameter_bifurcation(
    param_name: str,
    param_range: np.ndarray,
    base_params: dict,
    bifurcation_variable: str = 'E',
    node_idx: int = 0,
    save_path: str = None
):
    """
    单参数分岔图
    
    扫描参数：
    - 关键参数1：G（胶质细胞功能）[0.1, 1.0] - 预期看到健康→病理转变
    - 关键参数2：k_M（M的调制强度）[0, 5] - 预期看到正常→双稳态
    - 关键参数3：D（扩散系数）[0, 1] - 预期看到传播速度变化
    
    分析方法：
    1. 对每个参数值，运行长时间仿真（例如50秒）
    2. 取最后10秒的数据（去除瞬态）
    3. 提取局部极大值和极小值
    4. 绘制参数 vs 极值点的散点图
    
    图表：
    - X轴：扫描的参数值
    - Y轴：选定变量（E）的极值
    - 颜色区分：极大值（红色）vs 极小值（蓝色）
    - 应该能看到：
      * 不动点区域（极大值=极小值）
      * 振荡区域（极大值≠极小值，形成分叉）
      * 分岔点（突然出现/消失振荡）
    """

def two_parameter_phase_diagram(
    param1_name: str,
    param1_range: np.ndarray,
    param2_name: str,
    param2_range: np.ndarray,
    base_params: dict,
    save_path: str = None
):
    """
    双参数相图（计算量大，需要并行）
    
    推荐参数对：
    - (G, k_M) - 胶质功能 vs 阈值调制
    - (D, alpha) - 扩散 vs 活动驱动
    
    分析方法：
    1. 在参数网格上扫描
    2. 对每个参数组合，判断系统动力学类型：
       - 静息态（E < 0.2）
       - 稳态振荡（检测周期性）
       - 爆发振荡（间歇性高活动）
       - 持续癫痫态（E > 0.8持续）
    3. 用颜色编码不同动力学状态
    
    图表：
    - 2D热图
    - 颜色表示动力学类型
    - 边界线标注状态转换（分岔线）
    """

def compute_lyapunov_exponent(results: dict, node_idx: int = 0) -> float:
    """
    [高级] 计算最大Lyapunov指数
    
    用途：判断系统是否处于混沌态
    - λ < 0：稳定不动点
    - λ ≈ 0：周期振荡或准周期
    - λ > 0：混沌
    
    方法：使用Rosenstein算法或Wolf算法
    （需要引入专门的库，如 nolds 或自己实现）
    """
```

**输出文件：**
- `bifurcation_G.png` - G参数分岔图
- `bifurcation_kM.png` - k_M参数分岔图
- `phase_diagram_G_kM.png` - 双参数相图
- `bifurcation_data.csv` - 原始数据（便于后续分析）

---

## 四、开发流程（三阶段策略）

### **阶段1：单节点模型 - 动力学核心验证（1-2周）**

**目标：** 建立并验证单个脑区的5-ODE动力学模型，确保能够复现癫痫样振荡和分岔行为。

#### 4.1.1 核心仿真器（3-4天）
**任务清单：**
- [ ] 实现 `neural_mass_model.py`（统一框架，支持N=1和N>1）
  - [ ] 激活函数 `activation_function(x, M, R, params)`
    - [ ] Sigmoid实现：`S_max * f(R) / (1 + exp(...))`
    - [ ] Hill函数 `f(R)`：`R^n / (R_half^n + R^n)`
    - [ ] 数值稳定性处理（R的下界保护）
  - [ ] RHS计算 `compute_rhs(state, SC, L_eff, params)`
    - [ ] E和I的快速动力学
    - [ ] M的中速积累与扩散（L_eff=None时跳过扩散）
    - [ ] A的慢速适应性
    - [ ] R的超慢速资源消耗
    - [ ] 突触耦合项（SC=None时I_ext=0）
  - [ ] RK4积分器 `rk4_step(state, dt, ...)`
  - [ ] 主仿真循环 `simulate(T_total, dt, save_interval, ...)`
    - [ ] 下采样保存机制
    - [ ] 进度条显示
    - [ ] LFP计算：`LFP = E - I`

**验证测试：**
- [ ] 单节点不动点测试（N=1）
  - [ ] 健康参数（G=1.0）→ 低活动稳态
  - [ ] 病理参数（G=0.3）→ 振荡或高活动态
  - [ ] 验证时间尺度：tau_E < tau_M < tau_A < tau_R
- [ ] 数值精度测试
  - [ ] 不同dt（1e-4, 5e-5, 1e-5）的结果收敛性
  - [ ] 能量漂移检查

#### 4.1.2 可视化工具（2-3天）
**任务清单：**
- [ ] 实现 `visualization_tools.py`
  - [ ] `plot_timeseries(results, node_indices, save_path)`
    - [ ] 6个子图垂直堆叠：E, I, M, A, R, LFP
    - [ ] 多节点用不同颜色
    - [ ] 添加关键事件标注（振荡起始/终止）
  - [ ] `plot_3d_trajectory(results, node_idx, save_path)`
    - [ ] E-I-M相空间轨迹
    - [ ] 时间颜色编码
    - [ ] 初始/终止点高亮
  - [ ] `plot_phase_plane(results, node_idx, save_path)`
    - [ ] E-M平面投影（鞍结分岔可视化）
    - [ ] M-A平面投影（慢变量动力学）
  
**测试：**
- [ ] 生成示例图表
- [ ] 检查300 DPI保存质量
- [ ] 验证colorbar和图例清晰度

#### 4.1.3 分岔分析（3-4天）
**任务清单：**
- [ ] 实现 `bifurcation_analysis.py`
  - [ ] `single_parameter_bifurcation(param_name, param_range, ...)`
    - [ ] 自动参数扫描循环
    - [ ] 极值检测算法（scipy.signal.find_peaks）
    - [ ] 分岔图绘制（参数 vs 极值散点）
  - [ ] 关键参数扫描：
    - [ ] G（胶质细胞功能）：[0.1, 1.0]，步长0.02
    - [ ] k_M（M的调制强度）：[0, 5]，步长0.1
    - [ ] alpha（M的驱动强度）：[0, 1]，步长0.02
  - [ ] `two_parameter_phase_diagram(param1, param2, ...)`（可选）

**科学验证：**
- [ ] 确认存在双稳态区域
- [ ] 定位鞍结分岔点（振荡突然出现）
- [ ] 验证同宿分岔特征（周期发散）

**阶段1交付物：**
```
outputs/stage1/
├── single_node_healthy.png          # 健康态时间序列
├── single_node_epileptic.png        # 病理态时间序列
├── trajectory_3d_EIM.png            # 3D相空间轨迹
├── bifurcation_G.png                # G参数分岔图
├── bifurcation_kM.png               # k_M参数分岔图
├── phase_diagram_G_kM.png           # 双参数相图（可选）
└── stage1_validation_report.md     # 验证报告
```

---

### **阶段2A：网络模型 - 简化拉普拉斯版本（1-2周）**

**目标：** 扩展到148节点全脑网络，使用简化拉普拉斯实现耦合，验证传播模式。

#### 4.2.1 网络矩阵模块（1-2天）
**任务清单：**
- [ ] 实现 `network_matrices.py`
  - [ ] `load_structural_connectivity(csv_path)`
    - [ ] 读取 `fengling_SC.csv`
    - [ ] 验证形状 (148, 148)
  - [ ] `compute_simple_laplacian(SC, normalized)`
    - [ ] 对称化：W = (SC + SC.T) / 2
    - [ ] 计算度矩阵和拉普拉斯
  - [ ] `validate_structural_connectivity(SC)`
    - [ ] 对称性检查
    - [ ] 稀疏性统计
    - [ ] 孤立节点检测

**测试：**
- [ ] 验证拉普拉斯性质：`L @ ones(N) ≈ 0`
- [ ] 对称性：`||L - L.T|| < 1e-10`
- [ ] 半正定性：所有特征值 >= 0

#### 4.2.2 网络仿真（2-3天）
**任务清单：**
- [ ] 扩展 `neural_mass_model.py`
  - [ ] 确认统一框架支持N=148
  - [ ] 添加网络初始化：`NeuralMassModel(N_nodes=148, SC=..., L_eff=...)`
  - [ ] 测试突触耦合：`I_ext = C * (SC @ E)`
  - [ ] 测试扩散耦合：M方程加入 `-D * (L_simple @ M)`

**仿真实验：**
- [ ] 实验1：双节点同步（N=2，强耦合）
- [ ] 实验2：10节点小网络传播
- [ ] 实验3：148节点全网络
  - [ ] 健康态（无传播）
  - [ ] 病理态（癫痫传播）
  - [ ] 起始节点0注入刺激，观察传播路径

#### 4.2.3 网络可视化（2天）
**任务清单：**
- [ ] 扩展 `visualization_tools.py`
  - [ ] `plot_network_activity_heatmap(results, time_idx, save_path)`
    - [ ] 148个节点 × 5个变量的热图
    - [ ] 时间切片可视化
  - [ ] `plot_propagation_sequence(results, threshold, save_path)`
    - [ ] 自动检测每个节点的激活时刻
    - [ ] 绘制传播序列图（节点索引 vs 激活时间）
  - [ ] `create_propagation_animation(results, save_path)`（可选）
    - [ ] 动画展示活动波前扩散

**阶段2A交付物：**
```
outputs/stage2a/
├── network_healthy.png               # 全网络健康态
├── network_epileptic.png             # 全网络病理态
├── propagation_heatmap.png           # 传播热图
├── propagation_sequence.png          # 传播序列
├── connectivity_analysis.png         # SC和L_simple的可视化
└── stage2a_validation_report.md     # 验证报告
```

---

### **阶段2B：谱预处理与验证研究（并行进行，2-3周）**

**目标：** 实现基于FreeSurfer的谱拉普拉斯，并系统验证其相对于简化方法的优势。

**重要：** 此阶段可与阶段2A并行，或在阶段2A完成后开始。

#### 4.2B.1 几何预处理（3-5天）
**任务清单：**
- [ ] 实现 `geometric_preprocessing.py`
  - [ ] `precompute_geometric_bridge(freesurfer_dir, atlas, num_modes)`
    - [ ] 步骤1：加载皮层表面网格（lh/rh.pial）
    - [ ] 步骤2：构建稀疏拉普拉斯L_vertex（26万×26万）
    - [ ] 步骤3：稀疏特征分解（eigsh，200个模式）
    - [ ] 步骤4：加载Destrieux标注
    - [ ] 步骤5：构建桥梁矩阵Ψ（脑区平均）
    - [ ] 步骤6：计算L_eff = Ψ @ diag(Λ) @ Ψ^T
  - [ ] `save/load_geometric_preprocessing(...)`
    - [ ] 保存为compressed .npz文件
  
**测试与优化：**
- [ ] 内存优化（使用稀疏矩阵）
- [ ] 性能测试（预期10-30分钟）
- [ ] 验证结果可重复性

#### 4.2B.2 降维方法验证（4-5天）
**任务清单：**
- [ ] 实现 `laplacian_validation.py`
  - [ ] **协议1：谱特性对比**
    - [ ] `compare_laplacian_spectrum(L_simple, L_spectral)`
    - [ ] 特征值分布差异
    - [ ] 前10个特征向量的空间模式
    - [ ] 条件数对比
  - [ ] **协议2：纯扩散测试**
    - [ ] `simulate_diffusion_comparison(...)`
    - [ ] 初始条件：单点源（node_0 = 1.0）
    - [ ] 比较扩散速度、空间平滑性
  - [ ] **协议3：全网络仿真对比**
    - [ ] `full_network_simulation_comparison(...)`
    - [ ] 对比癫痫传播模式的差异
    - [ ] 量化指标：传播速度、累及范围、持续时间
  - [ ] `visualize_laplacian_comparison(...)` 
    - [ ] 生成完整验证报告图表
  - [ ] `make_recommendation(...)`
    - [ ] 基于数据给出方法选择建议

**科学问题：**
> "皮层几何的精细拓扑信息，对癫痫传播动力学的影响有多大？
> 在什么情况下必须使用谱方法？"

**阶段2B交付物：**
```
outputs/stage2b/
├── preprocessing_results.npz         # Ψ, Λ, region_names
├── laplacian_spectrum_comparison.png # 特征谱对比
├── eigenmodes_visualization.png      # 前6个本征模
├── diffusion_comparison.png          # 扩散测试对比
├── network_propagation_comparison.png # 全网络对比
├── quantitative_metrics.png          # 定量指标
├── validation_recommendation.txt     # 方法选择建议
└── stage2b_validation_report.pdf    # 完整验证报告（可发表）
```

---

### **阶段3：文档与交付（3-5天）**

#### 4.3.1 代码文档化（2天）
**任务清单：**
- [ ] 编写 `README.md`
  - [ ] 项目概述
  - [ ] 环境配置（conda环境veeg）
  - [ ] 快速开始（3个示例脚本）
  - [ ] 参数调优指南
- [ ] 编写 `API_REFERENCE.md`
  - [ ] 所有公开函数的API文档
  - [ ] 参数字典完整说明
- [ ] 代码注释完善
  - [ ] 所有函数添加docstring
  - [ ] 复杂算法添加行内注释

#### 4.3.2 演示脚本（2天）
**任务清单：**
- [ ] `demo_single_node.py` - 单节点动力学演示
- [ ] `demo_bifurcation.py` - 分岔分析演示
- [ ] `demo_network_propagation.py` - 网络传播演示
- [ ] `demo_laplacian_comparison.py` - 方法对比演示（如果阶段2B完成）

#### 4.3.3 测试与CI（1天）
**任务清单：**
- [ ] 单元测试覆盖（pytest）
  - [ ] 激活函数数值测试
  - [ ] RK4收敛性测试
  - [ ] 矩阵计算测试
- [ ] 集成测试
  - [ ] 端到端仿真测试
- [ ] 性能基准测试
  - [ ] 记录各模块运行时间

---

## 五、时间估算与里程碑

| 阶段 | 持续时间 | 里程碑 |
|------|----------|--------|
| **阶段1** | 1-2周 | 单节点模型验证完成，分岔图生成 |
| **阶段2A** | 1-2周 | 全网络仿真（简化拉普拉斯）成功 |
| **阶段2B** | 2-3周（并行） | 谱预处理实现，验证报告完成 |
| **阶段3** | 3-5天 | 文档完善，代码发布 |
| **总计** | **4-6周** | 完整框架交付 |

**关键决策点：**
- **里程碑1（2周）：** 阶段1完成后，评估单节点动力学是否符合预期
- **里程碑2（4周）：** 阶段2A完成后，决定是否启动阶段2B（谱预处理）
- **里程碑3（6周）：** 全部完成，准备论文写作

---

## 五、测试与验证

### 5.1 数值正确性测试

**测试1：能量守恒（近似）**
- 在没有外部输入和耗散很小的情况下，系统总活动应该缓慢衰减但不会突然爆炸

**测试2：时间尺度验证**
```python
# 单节点，固定其他变量，只观察一个变量的松弛时间
# 应该满足：
# - E, I 的松弛：~tau_E, tau_I (10-20 ms)
# - M 的松弛：~tau_M (0.5-2 s)
# - A 的松弛：~tau_A (5-20 s)
# - R 的松弛：~tau_R (60-300 s)
```

**测试3：分岔点定性验证**
- 根据文献，预期看到鞍结分岔（突然跳到振荡）和同宿分岔（振荡周期发散）

### 5.2 代码质量检查

**Linus标准：**
- [ ] 没有超过3层的嵌套循环
- [ ] 函数长度 < 100行（除了参数字典定义）
- [ ] 所有矩阵操作用@运算符（Python 3.5+），不用np.dot
- [ ] 变量命名清晰：`state` not `s`, `laplacian` not `L_mat`
- [ ] 禁止全局变量（除了常量）
- [ ] 禁止修改输入参数（所有函数应该是纯函数或返回新对象）

**性能检查：**
```python
# 使用cProfile分析瓶颈
python -m cProfile -o profile.stats demo_full_simulation.py
python -c "import pstats; p=pstats.Stats('profile.stats'); p.sort_stats('time').print_stats(20)"

# 预期瓶颈：
# 1. compute_rhs 中的激活函数计算
# 2. 矩阵乘法 SC @ E 和 L @ M
# 3. RK4的4次函数求值
```

---

## 六、风险与挑战

### 6.1 数值稳定性
**问题：** Hill函数在R→0时可能导致数值下溢
**解决方案：**
```python
# 添加小的正则化项
R_safe = np.maximum(R, 1e-8)
f_R = R_safe**n / (R_half**n + R_safe**n)
```

### 6.2 刚性问题
**问题：** 时间尺度跨越4个数量级（毫秒到分钟），可能出现刚性ODE
**解决方案：**
- 先用固定步长RK4测试（已知tau_E是最快的）
- 如果出现数值振荡，考虑：
  1. 减小dt（例如dt=1e-5）
  2. 切换到隐式方法（scipy.integrate.solve_ivp，method='BDF'）
  3. 使用算子分裂法（快慢变量分开积分）

### 6.3 内存限制
**问题：** 长时间仿真（例如10分钟）会产生海量数据
**解决方案：**
- 实时分析：只保存统计量（均值、方差、功率谱）
- 分段保存：每10秒保存一次，写入磁盘后清空内存
- 自适应保存：只在检测到高活动时密集保存

### 6.4 参数敏感性
**问题：** 文档中很多参数标注为"需调试"
**解决方案：**
- 第一步：实现自动参数拟合（如果有实验数据）
- 第二步：手动调参流程：
  1. 先调w_EE, w_EI等，确保E-I能产生振荡
  2. 再调alpha, k_M，确保M能触发高活动
  3. 最后调beta, eta，确保A和R能终止活动
- 记录所有成功的参数配置（建立参数库）

---

## 七、预期输出示例

### 7.1 健康态（G=1.0）
```
时间序列特征：
- E, I：低幅度噪声波动（~0.1-0.3）
- M：快速被胶质细胞清除，保持低水平（~0.1）
- A：几乎不累积（~0.05）
- R：保持在R_0附近（~1.0）
- LFP：小幅度不规则振荡，无明显节律

E-I-M轨迹：
- 收敛到不动点或小振幅极限环
- 轨迹紧凑，不发散
```

### 7.2 病理态（G=0.3, k_M=3.0）
```
时间序列特征：
- E, I：周期性爆发（每5-10秒一次）
- M：在每次爆发时累积到高值（~2.0），缓慢衰减
- A：在持续爆发后缓慢累积（~1.5），导致发作终止
- R：在长时间发作后下降到~0.6，触发发作后抑制
- LFP：典型的LPD模式（1-2Hz周期性尖波）

E-I-M轨迹：
- 大振幅极限环
- 轨迹在M方向大幅度偏移（反映阈值降低）
- 如果A累积，轨迹会螺旋内卷回到低活动区
```

### 7.3 网络传播模式
```
活动热图（时间切片）：
t = 0s：  所有节点低活动（蓝色）
t = 2s：  起始节点（如索引0）开始高活动（红色）
t = 4s：  通过SC连接传播到相邻节点
t = 6s：  形成空间波前（如果D>0，还有扩散传播）
t = 10s： A累积，全局活动下降，返回蓝色
```

---

## 八、后续扩展方向

### 8.1 短期扩展（1-2周）
- [ ] 添加异质性：不同节点有不同的G值（模拟病灶区）
- [ ] 添加噪声：Ornstein-Uhlenbeck过程驱动I_ext
- [ ] 实现参数自动拟合（如果有EEG数据）
- [ ] GPU加速（使用CuPy替换NumPy）

### 8.2 中期扩展（1-2月）
- [ ] 实现虚拟脑电图（EEG）：从LFP通过导联矩阵投影
- [ ] 频谱分析：计算功率谱密度，识别特征频段
- [ ] 连接性分析：计算相位锁定值（PLV）、格兰杰因果
- [ ] 与真实EEG数据对比验证

### 8.3 长期扩展（科研方向）
- [ ] 整合更多生理机制（血管耦合、代谢反馈）
- [ ] 发作预测：训练机器学习模型，从M和A轨迹预测癫痫起始
- [ ] 治疗仿真：测试虚拟药物（修改参数）或电刺激效果
- [ ] 发表论文：模型验证 + 临床应用

---

## 九、参考文献与资源

### 9.1 模型理论基础
- Wilson-Cowan模型 (1972) - E-I群体动力学经典
- Jirsa et al. Epileptor (2014) - 癫痫分岔理论
- 细胞外K+与兴奋性 - Fröhlich et al. (2008)
- Na+/K+泵的适应性 - Dijkstra et al. (2016)

### 9.2 数值方法
- 刚性ODE求解：Hairer & Wanner (1996)
- 分岔分析：Kuznetsov (2004) "Elements of Applied Bifurcation Theory"

### 9.3 代码参考
- Brian2 (神经元模拟器) - 参考其ODE求解架构
- TVB (The Virtual Brain) - 参考其网络耦合实现

---

## 十、三阶段策略的合理性分析

### **为什么分三个阶段？**

**Linus的批判性思考：**

1. **单节点优先（阶段1）= 数据结构正确**
   - "Bad programmers worry about the code. Good programmers worry about data structures."
   - 在一个节点上验证动力学 = 在最简单的数据结构上调试
   - 如果单节点都不对，网络肯定是垃圾

2. **简化拉普拉斯优先（阶段2A）= 拒绝过早优化**
   - "Premature optimization is the root of all evil."
   - 谱预处理需要10-30分钟计算 + 可能的数值问题
   - 先用5分钟的简化方法跑通，再决定是否需要"更好"的方法
   - 理论 vs 实践：也许简化方法已经足够好

3. **谱方法作为独立验证（阶段2B）= 科学严谨性**
   - "Talk is cheap. Show me the data."
   - 不是"谱方法一定更好"，而是"用数据证明是否更好"
   - 验证研究本身可以发表独立论文
   - 如果差异< 5%，就不要浪费30分钟预处理时间

### **三阶段的依赖关系**

```
阶段1（必须）
    ├─→ 阶段2A（必须）
    │       └─→ 阶段3（交付）
    │
    └─→ 阶段2B（可选，科研价值）
            └─→ 阶段3+（高级交付）
```

**关键洞察：**
- 阶段2B是**科研模块**，不是工程依赖
- 即使不做阶段2B，也能完成全部仿真任务
- 阶段2B的价值在于**方法学贡献**，可独立发表

### **风险最小化策略**

| 风险 | 传统方案 | 三阶段方案 |
|------|---------|-----------|
| 单节点动力学错误 | 在148节点网络中调试（地狱） | 在N=1时发现并修复（轻松） |
| 谱预处理失败 | 项目停滞 | 用简化拉普拉斯继续（不阻塞） |
| 参数难调 | 148个节点×20个参数 | 1个节点×20个参数 |
| 代码重构 | 推翻重来 | 统一框架，只需扩展 |

---

## 十一、开发者备忘

### **Linus的忠告**

1. **"Talk is cheap. Show me the code."**
   - 这个文档写得再好，不如一个能跑的demo
   - 优先实现最小可用版本（MVP）：单节点 + 基本可视化
   
2. **"Premature optimization is the root of all evil."**
   - 先让代码正确运行
   - 再用profiler找瓶颈
   - 最后才加Numba/GPU
   
3. **"Good taste in code is like good taste in music."**
   - 如果看到一个函数超过100行 → 拆分它
   - 如果看到重复的代码 → 抽象它
   - 如果看到复杂的if-else → 重新设计数据结构
   
4. **"Nobody should start to undertake a large project."**
   - 每次只做一小块
   - 每块都要能独立测试
   - 整合时才能不慌乱

5. **"The only way to do good work is to start."**
   - 阶段1现在就可以开始
   - 不需要等FreeSurfer数据处理完
   - 不需要等谱预处理跑完
   - **立即行动：从 `neural_mass_model.py` 开始**

### **批判性检查清单**

在每个阶段结束前，问自己：

**阶段1检查：**
- [ ] 单节点能产生振荡吗？
- [ ] 分岔图有明确的双稳态区域吗？
- [ ] 时间尺度分离清晰吗（tau_E << tau_M << tau_A << tau_R）？
- [ ] 如果答案是否，**停下来修复，不要进入阶段2**

**阶段2A检查：**
- [ ] 网络能传播吗？
- [ ] 传播速度合理吗（秒级而非毫秒级）？
- [ ] SC矩阵的稀疏性被正确利用了吗？
- [ ] 如果答案是否，**回到单节点检查参数**

**阶段2B决策：**
- [ ] 简化拉普拉斯的结果令人满意吗？
- [ ] 如果是，**跳过阶段2B，直接写论文**
- [ ] 如果不是，或需要方法学贡献，**启动阶段2B**

---

## 十二、快速启动指南

### **今天就开始（第1天）**

```bash
# 1. 创建conda环境
conda create -n veeg python=3.9
conda activate veeg
conda install numpy scipy matplotlib numba -y
pip install mne nibabel  # 为阶段2B准备，可选

# 2. 创建项目结构
cd /Users/leijiaxin/Desktop/Pys/FHN
mkdir -p outputs/stage1 outputs/stage2a outputs/stage2b

# 3. 开始编码（从最简单的开始）
# 创建 neural_mass_model.py 的骨架
```

### **第一个里程碑（1周目标）**

```python
# 目标：运行这段代码并看到振荡
from neural_mass_model import NeuralMassModel

params = {...}  # 健康参数
model = NeuralMassModel(N_nodes=1, params=params)
results = model.simulate(T_total=10.0, dt=1e-4)

# 预期输出：E和I的低幅度噪声波动
print(f"E范围: [{results['E'].min():.3f}, {results['E'].max():.3f}]")
# 应该看到：E范围: [0.05, 0.25]

# 切换到病理参数
params['G'] = 0.3  # 降低胶质细胞功能
model_epi = NeuralMassModel(N_nodes=1, params=params)
results_epi = model_epi.simulate(T_total=10.0, dt=1e-4)

# 预期输出：E和I的周期性爆发
print(f"E范围: [{results_epi['E'].min():.3f}, {results_epi['E'].max():.3f}]")
# 应该看到：E范围: [0.05, 0.85]（明显更大）
```

**如果这段代码能跑，恭喜你，阶段1已经成功了50%。**

---

**当前状态：** 开发文档V2.0完成 ✅  
**文档特点：**
- ✅ 三阶段渐进式策略
- ✅ 统一数据结构（单节点和网络）
- ✅ 谱预处理作为独立验证研究
- ✅ 清晰的依赖关系和决策点
- ✅ 详细的API规格和测试协议

**下一步行动：**
1. **立即开始：** 创建 `neural_mass_model.py`，实现激活函数
2. **第1周目标：** 单节点健康态和病理态验证
3. **第2周目标：** 分岔图生成
4. **第3-4周：** 网络模型（简化拉普拉斯）
5. **第5-6周（可选）：** 谱预处理验证研究

---
*文档版本：V2.0 (更新：整合谱预处理，三阶段策略)*  
*最后更新：2025-10-05*  
*作者：基于Linus Torvalds工程哲学的AI助手*  
*核心原则：数据结构优先 | 零分支设计 | 拒绝过早优化 | 向后兼容*
