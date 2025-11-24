import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
import time
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal import find_peaks, welch

# ==========================================================
# 1. Model v6.0 Components & Parameters
# ==========================================================

class ModelParameters:
    def __init__(self):
        # --- FHN Parameters ---
        self.a_osc = 0.5     # Value for oscillating neurons
        self.a_rest = 1.0    # Value for quiescent (excitable) neurons - reduced for easier recruitment
        self.a = None        # Heterogeneous array, set up during simulation run
        self.b = 0.8
        self.I_ext = 0.5

        # --- v6.0: Decoupled Recruitment & Plasticity ---
        self.K_rec = 1200.0    # NEW: Reduced from 5000 for more realistic recruitment
        self.SC = None       # Structural Connectivity Matrix
        self.max_a_modulation = .6  # NEW: Maximum allowed modulation to prevent instability

        # Plasticity for Phase Coupling (dK/dt & dτ/dt term)
        self.eta = 0.015      # Hebbian learning rate (Increased for stronger clustering)
        self.delta = 0.01    # Decay rate for K_ij
        self.K_0 = .5       # Baseline for plastic coupling K_ij (can be reset to 1.0)

        # --- τ Dynamics Parameters ---
        self.gamma = 0.05    # τ recovery rate
        self.tau_0 = 10    # Intrinsic τ baseline

        # --- Geometry & Gating Parameters ---
        self.v_c = None      # Center for phase calculation (based on oscillatory neurons)
        self.w_c = None
        self.A_th = None
        self.beta = 20.0     # Steepness of the sigmoid gating function

        # --- Network & Simulation Parameters ---
        self.N = 148
        self.T_total = 3000.0 # Shorter simulation time as requested
        self.dt = 0.1       # Smaller timestep for stability with the new equations

        # --- Noise Parameters ---
        self.noise_strength = 0.05   # NEW: White noise strength for both v and w
        self.enable_noise = True     # NEW: Flag to enable/disable noise

        # --- v6.1: Intrinsic Plasticity Parameters ---
        self.eta_a = 0.002           # NEW: Learning rate for a plasticity (very slow)
        self.delta_a = 0.0001        # NEW: Recovery rate for a (extremely slow)
        self.v_th_a = 0.5            # NEW: Voltage threshold for triggering a change
        self.a_baseline_rest = 1.0   # NEW: Baseline value for a (rest state)
        self.a_baseline_osc = 0.5    # NEW: Baseline value for a (oscillatory state)

        # self.delay_mean_ms = 5.0
        # self.delay_std_ms = 1.0
        # self.delay_matrix = None  # To be set after SC is loaded

    def __str__(self):
        # Abridged version for clarity
        return (
            f"Model v6.1 Parameters:\n"
            f"  FHN: a_osc={self.a_osc}, a_rest={self.a_rest}, b={self.b}, I_ext={self.I_ext}\n"
            f"  Recruitment: K_rec={self.K_rec}, max_modulation={self.max_a_modulation}\n"
            f"  Plasticity: η={self.eta}, δ={self.delta}, K₀={self.K_0}\n"
            f"  Intrinsic Plasticity: η_a={self.eta_a}, δ_a={self.delta_a}, v_th={self.v_th_a}\n"
            f"  τ Dynamics: γ={self.gamma}, τ₀={self.tau_0}\n"
            f"  Noise: strength={self.noise_strength}, enabled={self.enable_noise}\n"
            f"  Network: N={self.N}, T_total={self.T_total}, dt={self.dt}\n"
        )

# ==========================================================
# 4. Region Names and Node Selection
# ==========================================================

def load_region_names(filename='fenglingRegion_names_Destrieux.txt'):
    """
    Load region names from the Destrieux atlas file.
    
    Parameters:
    -----------
    filename : str
        Path to the region names file
        
    Returns:
    --------
    region_names : list
        List of cleaned region names (without 'ctx_' prefix)
    region_names_full : list
        List of full region names (with 'ctx_' prefix)
    """
    print(f"Loading region names from {filename}...")
    
    region_names_full = []
    region_names = []
    
    with open(filename, 'r') as f:
        for line in f:
            if line.strip():  # Skip empty lines
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    full_name = parts[1]
                    region_names_full.append(full_name)
                    
                    # Remove 'ctx_' prefix if present
                    if full_name.startswith('ctx_'):
                        clean_name = full_name[4:]  # Remove 'ctx_' (4 characters)
                    else:
                        clean_name = full_name
                    region_names.append(clean_name)
    
    print(f"Loaded {len(region_names)} region names")
    return region_names, region_names_full

def find_oscillating_nodes_by_name(region_names_full, target_regions):
    """
    Find the indices of specific regions to be set as oscillating nodes.
    
    Parameters:
    -----------
    region_names_full : list
        List of full region names
    target_regions : list
        List of target region names to find
        
    Returns:
    --------
    oscillating_indices : np.ndarray
        Array of indices for the target regions
    """
    oscillating_indices = []
    
    for target in target_regions:
        try:
            idx = region_names_full.index(target)
            oscillating_indices.append(idx)
            print(f"Found target region '{target}' at index {idx}")
        except ValueError:
            print(f"Warning: Target region '{target}' not found in region list")
    
    if len(oscillating_indices) == 0:
        print("No target regions found! Using default random selection.")
        return None
    
    return np.array(oscillating_indices)

# ==========================================================
# 5. Simulation Pre-computation
# ==========================================================

def load_sc_matrix(filename):
    """
    Loads and normalizes the structural connectivity matrix from a file.
    This uses pandas for robust parsing of space-delimited files.
    """
    print(f"Loading SC matrix from {filename}...")
    # Use pandas to robustly read the space-delimited file, as it's more flexible
    # than np.loadtxt for complex delimiters.
    try:
        SC = pd.read_csv(filename, header=None, sep=r'\s+').values
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        raise

    # Normalize by the maximum value in the matrix so that max(SC) = 1
    sc_max = np.nanmax(SC)
    if sc_max > 0:
        SC = SC / sc_max
    else:
        print("Warning: SC matrix max value is 0 or all NaN. Not normalizing.")

    # Enhance connectivity for better recruitment dynamics
    # Scale up the matrix to make the network less sparse
    connectivity_amplification = 10.0
    SC = SC * connectivity_amplification
    print(f"Applied connectivity amplification factor: {connectivity_amplification}")
    print(f"New SC statistics: max={np.max(SC):.3f}, mean={np.mean(SC):.6f}")

    return SC

def find_fixed_point(a_val, params):
    """Finds the fixed point (v_c, w_c) of the FHN system for a given 'a'."""
    def equations(p):
        v, w = p
        eq1 = v - v**3 / 3 - w + params.I_ext
        eq2 = v + a_val - params.b * w
        return (eq1, eq2)
    v_c, w_c = fsolve(equations, (0.0, 0.0))
    return v_c, w_c

def find_amplitude_threshold(osc_params, params):
    """Simulates a single FHN oscillator to find its limit cycle amplitude range."""
    print("Running single oscillator simulation to determine A_th...")
    v, w = 0.0, 0.0
    tau = params.tau_0
    settle_steps = int(10 * tau / params.dt)
    for _ in range(settle_steps):
        dv = v - v**3/3 - w + osc_params['I_ext']
        dw = (v + osc_params['a'] - osc_params['b']*w) / tau
        v += dv * params.dt; w += dw * params.dt
    record_steps = int(5 * tau / params.dt)
    amplitudes = []
    for _ in range(record_steps):
        dv = v - v**3/3 - w + osc_params['I_ext']
        dw = (v + osc_params['a'] - osc_params['b']*w) / tau
        v += dv * params.dt; w += dw * params.dt
        amp = np.sqrt((v - osc_params['v_c'])**2 + (w - osc_params['w_c'])**2)
        amplitudes.append(amp)
    A_min = np.min(amplitudes); A_max = np.max(amplitudes)
    A_th = 0.95 * A_min
    R_approx = (A_min + A_max) / 2.0
    print(f"Single oscillator analysis complete. Min amplitude: {A_min:.4f}. Setting A_th to {A_th:.4f}")
    return A_th, R_approx

# ==========================================================
# 2. Core Dynamic Equations (The ODE System)
# ==========================================================

def fhn_system_rhs_v2(t, Y, params):
    """
    Calculates derivatives for Model v6.1. State vector Y contains:
    [v_1,...,v_N, w_1,...,w_N, tau_1,...,tau_N, a_1,...,a_N, K_11, K_12,...,K_NN]
    """
    N = params.N
    # --- Unpack state vector Y ---
    v = Y[0 : N]
    w = Y[N : 2*N]
    tau = Y[2*N : 3*N]
    a = Y[3*N : 4*N]  # NEW: Dynamic a values
    K_matrix = Y[4*N :].reshape((N, N))

    # --- Part 1: Pre-calculation of Auxiliary Variables ---
    v_centered = v - params.v_c
    w_centered = w - params.w_c
    A = np.sqrt(v_centered**2 + w_centered**2)
    phi = np.arctan2(w_centered, v_centered)
    G = 1.0 / (1.0 + np.exp(-params.beta * (A - params.A_th)))

    # --- Part 2: Calculation of Derivatives (v6.0 Logic) ---
    # Generate white noise for each node (if enabled)
    if params.enable_noise:
        # White noise: dW/dt ~ N(0, noise_strength^2 / dt)
        noise_v = np.random.normal(0, params.noise_strength / np.sqrt(params.dt), N)
        noise_w = np.random.normal(0, params.noise_strength / np.sqrt(params.dt), N)
    else:
        noise_v = np.zeros(N)
        noise_w = np.zeros(N)

    # --- 延迟SC输入 ---
    # if v_history_buffer is not None and params.delay_matrix is not None:
    #     v_delayed = np.zeros(N)
    #     for i in range(N):
    #         # 对每个节点i，SC输入来自所有j，延迟为delay_matrix[i, j]
    #         v_inputs = np.zeros(N)
    #         for j in range(N):
    #                 delay = params.delay_matrix[i, j]
    #                 # 取历史buffer中合适的v_j
    #                 if delay < len(v_history_buffer):
    #                     v_inputs[j] = v_history_buffer[-1 - delay][j]
    #                 else:
    #                     v_inputs[j] = v_history_buffer[0][j]  # 超出历史范围用最早的
    #         v_delayed[i] = np.dot(params.SC[i, :], v_inputs)
    # else:
    #     v_delayed = params.SC @ v
    v_delayed = params.SC @ v

    # Eq 1: dv/dt (v6.0: No direct network input + noise)
    dv_dt = v - v**3 / 3 - w + params.I_ext + noise_v

    # Eq 2: dw/dt (v6.1: Use dynamic a values + recruitment + noise)
    a_modulation = (params.K_rec / N) * v_delayed
    # Apply upper limit to prevent network explosion
    a_modulation = np.clip(a_modulation, 0, params.max_a_modulation)
    a_effective = a - a_modulation  # Now use dynamic a values
    # Add numerical stability: clamp a_effective to reasonable range
    a_effective = np.clip(a_effective, 0.1, 2.0)
    dw_dt = (1 / tau) * (v + a_effective - params.b * w) + noise_w

    # Eq 3: da/dt (v6.1: Intrinsic plasticity - very slow dynamics)
    # Sigmoid activation based on voltage threshold
    v_activation = 1.0 / (1.0 + np.exp(-10.0 * (v - params.v_th_a)))
    # Each node has its own baseline (initially set by oscillator/rest identity)
    a_baselines = np.where(a < 0.75, params.a_baseline_osc, params.a_baseline_rest)
    da_dt = -params.delta_a * (a - a_baselines) - params.eta_a * v_activation

    # Eq 4: dτ/dt (v6.1: Sync via plastic K_ij)
    dtau_dt = np.zeros(N)
    for i in range(N):
        sin_diff = np.sin(phi - phi[i]) # phi_j - phi_i for all j
        coupling_sum = np.sum(K_matrix[i, :] * G * sin_diff)
        dtau_dt[i] = -params.gamma * (tau[i] - params.tau_0) - (1/N) * coupling_sum

    # Eq 5: dK/dt (Hebbian plasticity, unchanged)
    gating_matrix = G[:, np.newaxis] * G[np.newaxis, :]
    cos_diff_matrix = np.cos(phi[np.newaxis, :] - phi[:, np.newaxis])
    dK_dt_matrix = -params.delta * (K_matrix - params.K_0) + params.eta * gating_matrix * cos_diff_matrix
    np.fill_diagonal(dK_dt_matrix, 0)

    # --- Part 3: Return all derivatives, flattened ---
    return np.concatenate([dv_dt, dw_dt, dtau_dt, da_dt, dK_dt_matrix.flatten()])

# ==========================================================
# 3. ODE Solver (RK4)
# ==========================================================

def rk4_step(t, Y, dt, rhs_func, params):
    """Performs a single step of the 4th-order Runge-Kutta method."""
    k1 = dt * rhs_func(t, Y, params)
    k2 = dt * rhs_func(t + dt/2, Y + k1/2, params)
    k3 = dt * rhs_func(t + dt/2, Y + k2/2, params)
    k4 = dt * rhs_func(t + dt, Y + k3, params)
    Y_new = Y + (k1 + 2*k2 + 2*k3 + k4) / 6
    return Y_new

# ==========================================================
# 6. Main Simulation & Visualization
# ==========================================================

def run_simulation():
    """Main function to set up and run the entire simulation."""
    params = ModelParameters()
    N = params.N
    
    # --- Pre-computation & Setup ---
    # Load region names
    region_names, region_names_full = load_region_names('Data/fenglingRegion_names_Destrieux.txt')
    
    # Specify target regions for oscillating nodes
    target_oscillating_regions = [
        'ctx_rh_G_precuneus',
        'ctx_rh_S_subparietal'
    ]
    
    # Find oscillating nodes by name
    oscillating_indices = find_oscillating_nodes_by_name(region_names_full, target_oscillating_regions)
    
    # Fallback to random selection if target regions not found
    if oscillating_indices is None:
        print("Using fallback random selection...")
        n_oscillating = 5
        np.random.seed(42)
        oscillating_indices = np.random.choice(np.arange(N), size=n_oscillating, replace=False)
    
    print(f"Oscillating nodes: {oscillating_indices}")
    print(f"Oscillating regions: {[region_names_full[i] for i in oscillating_indices]}")
    print(f"Clean region names: {[region_names[i] for i in oscillating_indices]}")
    
    # Calculate number of oscillating nodes based on actual selection
    n_oscillating = len(oscillating_indices)
    
    params.a = np.full(N, params.a_rest)
    params.a[oscillating_indices] = params.a_osc
    
    # Load the structural connectivity matrix from the provided file
    params.SC = load_sc_matrix('Data/fengling_SC.csv')
    if params.SC.shape != (N, N):
        raise ValueError(f"Loaded SC matrix shape {params.SC.shape} does not match N={N}")

    # --- 延迟矩阵 ---
    # delay_matrix_ms = np.random.normal(loc=params.delay_mean_ms, scale=params.delay_std_ms, size=(N, N))
    # delay_matrix_ms = np.clip(delay_matrix_ms, 0, None)  # No negative delays
    # params.delay_matrix = (delay_matrix_ms / params.dt).astype(int)  # Convert ms to steps
    # max_delay_steps = np.max(params.delay_matrix)

    v_c_osc, w_c_osc = find_fixed_point(params.a_osc, params)
    v_c_rest, w_c_rest = find_fixed_point(params.a_rest, params)
    params.v_c, params.w_c = v_c_osc, w_c_osc

    osc_neuron_params = {'a': params.a_osc, 'b': params.b, 'I_ext': params.I_ext, 'v_c': v_c_osc, 'w_c': w_c_osc}
    params.A_th, R_approx = find_amplitude_threshold(osc_neuron_params, params)
    
    print("\nStarting simulation for Model v6.1...")
    print(params)

    # --- Initial Conditions ---
    np.random.seed(42)
    # v, w, tau
    Y0_v = np.zeros(N); Y0_w = np.zeros(N)
    
    # Oscillating group (specific brain regions)
    phases = np.linspace(0, 2 * np.pi, n_oscillating, endpoint=False)
    Y0_v[oscillating_indices] = v_c_osc + R_approx * np.cos(phases)
    Y0_w[oscillating_indices] = w_c_osc + R_approx * np.sin(phases)

    # Quiescent group (the rest)
    quiescent_indices = np.setdiff1d(np.arange(N), oscillating_indices)
    Y0_v[quiescent_indices] = v_c_rest
    Y0_w[quiescent_indices] = w_c_rest
    
    Y0_tau = params.tau_0 + np.random.uniform(-0.5, 0.5, N)
    
    # Initial a values
    Y0_a = params.a.copy()  # Start with static a values
    
    # K_ij matrix
    Y0_K = np.full((N, N), params.K_0)
    np.fill_diagonal(Y0_K, 0)

    # Assemble the full state vector
    Y0 = np.concatenate([Y0_v, Y0_w, Y0_tau, Y0_a, Y0_K.flatten()])

    # --- Simulation Loop ---
    num_steps = int(params.T_total / params.dt)
    history = np.zeros((num_steps, len(Y0)))
    time_points = np.linspace(0, params.T_total, num_steps)
    
    # --- v历史buffer用于延迟 ---
    # v_history_buffer = [Y0_v.copy() for _ in range(max_delay_steps+1)]
    
    Y = Y0.copy()
    start_time = time.time()
    for i in range(num_steps):
        if np.isnan(Y).any():
            print(f"NaN detected at step {i}. Stopping simulation.")
            # Trim history and time_points to valid steps
            history = history[:i]
            time_points = time_points[:i]
            break
        history[i] = Y
        # 取当前v
        # v_current = Y[0:N].copy()
        # v_history_buffer.append(v_current)
        # if len(v_history_buffer) > (max_delay_steps+1):
        #     v_history_buffer.pop(0)
        Y = rk4_step(time_points[i], Y, params.dt, fhn_system_rhs_v2, params)
    print(f"\nSimulation finished in {time.time() - start_time:.2f} seconds.")
    
    return time_points, history, params, oscillating_indices, region_names

def plot_results(time_points, history, params, oscillating_indices, region_names=None, region_names_full=None):
    """Visualizes the simulation results for Model V2.0."""
    if len(history) == 0:
        print("No data to plot. Simulation may have failed immediately.")
        return
        
    N = params.N
    # --- Unpack History ---
    v_hist = history[:, 0:N]
    w_hist = history[:, N:2*N]
    tau_hist = history[:, 2*N:3*N]
    a_hist = history[:, 3*N:4*N]  # NEW: Dynamic a values
    K_hist = history[:, 4*N:].reshape((-1, N, N))
    
    # --- Global Plotting Settings ---
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['axes.grid'] = False
    
    n_oscillating = len(oscillating_indices)
    
    # --- Color scheme based on hemisphere and oscillating state ---
    # Define colors: light red (left oscillating), dark red (right oscillating)
    # light blue (left quiescent), dark blue (right quiescent)
    colors = []
    for i in range(N):
        if region_names_full is not None and i < len(region_names_full):
            region_name = region_names_full[i]
            is_left = region_name.startswith('ctx_lh_')
            is_oscillating = i in oscillating_indices
            
            if is_oscillating:
                if is_left:
                    colors.append('lightcoral')  # Light red for left oscillating
                else:
                    colors.append('darkred')     # Dark red for right oscillating
            else:
                if is_left:
                    colors.append('#77BEF0')     # Light blue for left quiescent (user specified)
                else:
                    colors.append('#113F67')     # Dark blue for right quiescent (user specified)
        else:
            # Fallback to original scheme if region names not available
            colors.append('red' if i in oscillating_indices else 'darkblue')

    # --- Select a subset of nodes for the first plot ---
    n_plot = 20
    quiescent_indices = np.setdiff1d(np.arange(N), oscillating_indices)
    # Ensure we don't try to select more quiescent nodes than available
    n_quiescent_to_plot = min(len(quiescent_indices), n_plot - n_oscillating)
    np.random.seed(42) # for reproducible subset
    quiescent_to_plot = np.random.choice(quiescent_indices, size=n_quiescent_to_plot, replace=False)
    indices_to_plot = np.sort(np.concatenate([oscillating_indices, quiescent_to_plot]))

    # Create labels for plotting - remove node numbers and lh/rh prefixes
    if region_names is not None:
        plot_labels = []
        for i in indices_to_plot:
            if i < len(region_names):
                # Remove lh_ or rh_ prefix from region names
                clean_name = region_names[i]
                if clean_name.startswith('lh_'):
                    clean_name = clean_name[3:]  # Remove 'lh_'
                elif clean_name.startswith('rh_'):
                    clean_name = clean_name[3:]  # Remove 'rh_'
                plot_labels.append(clean_name)
            else:
                plot_labels.append(f"Node {i+1}")
    else:
        plot_labels = [str(i+1) for i in indices_to_plot]

    fig = plt.figure(figsize=(20, 26))
    gs = fig.add_gridspec(5, 1, height_ratios=[2.5, 1, 2, 1, 1], hspace=0.6)

    # --- Row 1: Stacked v(t) for a subset of nodes ---
    ax1 = fig.add_subplot(gs[0])
    v_subset_hist = v_hist[:, indices_to_plot]
    v_range = np.ptp(v_subset_hist); offset = v_range * 1.5 if v_range > 0 else 1.5
    
    for plot_idx, node_idx in enumerate(indices_to_plot):
        linestyle = '-' if node_idx in oscillating_indices else '--'
        ax1.plot(time_points, v_hist[:, node_idx] + plot_idx * offset, color=colors[node_idx], linewidth=1, linestyle=linestyle)
        
    ax1.set_yticks(np.arange(len(indices_to_plot)) * offset)
    ax1.set_yticklabels(plot_labels, fontsize=8)
    ax1.set_title('Stacked Time Series of v(t) (Subset of 20 Nodes)'); ax1.set_xlabel('Time'); ax1.set_ylabel('Brain Region'); ax1.set_xlim(left=0, right=time_points[-1])

    # --- Row 2: SC Matrix and Phase Planes ---
    gs_row2 = gs[1].subgridspec(1, 3, wspace=0.5)
    
    # Panel 2a: Structural Connectivity Matrix
    ax2a = fig.add_subplot(gs_row2[0])
    # Use LogNorm as requested for better visualization of connectivity strength distribution
    norm = mcolors.LogNorm(vmin=1e-7, vmax=np.max(params.SC))
    im = ax2a.imshow(params.SC, norm=norm, cmap=cm.Blues, interpolation='none')
    fig.colorbar(im, ax=ax2a, fraction=0.046, pad=0.04)
    ax2a.set_title('Structural Connectivity (SC)', fontsize=18.0)
    ax2a.set_ylabel('Target Neuron (i)', fontsize=16.0)
    ax2a.set_xlabel('Source Neuron (j)', fontsize=16.0)

    # Panel 2b: Quiescent Neuron Phase Plane
    ax2b = fig.add_subplot(gs_row2[1])
    
    def plot_phase_plane(ax, a_val, neuron_idx, title):
        v_c_local, w_c_local = find_fixed_point(a_val, params)
        v_min, v_max = -2.5, 2.5; w_min, w_max = -1.5, 2.5
        v_plot_range = np.linspace(v_min, v_max, 20); w_plot_range = np.linspace(w_min, w_max, 20)
        V, W = np.meshgrid(v_plot_range, w_plot_range)
        dV = V - V**3 / 3 - W + params.I_ext # Uncoupled field
        dW = (V + a_val - params.b * W) / params.tau_0
        ax.quiver(V, W, dV, dW, color='lightgray', scale=40, width=0.003)
        v_null_line = np.linspace(v_min, v_max, 200)
        w_v_null = v_null_line - v_null_line**3 / 3 + params.I_ext
        w_w_null = (v_null_line + a_val) / params.b
        ax.plot(v_null_line, w_v_null, 'r-', label='v-nullcline'); ax.plot(v_null_line, w_w_null, 'g-', label='w-nullcline')
        ax.plot(v_hist[:, neuron_idx], w_hist[:, neuron_idx], color=colors[neuron_idx], alpha=0.9, label=f'Osc {neuron_idx+1} Traj.')
        ax.plot(v_hist[0, neuron_idx], w_hist[0, neuron_idx], 'o', color=colors[neuron_idx], markersize=8, markeredgecolor='k')
        ax.plot([v_c_local], [w_c_local], 'k*', markersize=15, label='Fixed Point')
        ax.set_title(title); ax.set_xlabel('v'); ax.set_ylabel('w'); ax.legend(); ax.set_xlim(v_min, v_max); ax.set_ylim(w_min, w_max)
    
    plot_phase_plane(ax2b, params.a_rest, quiescent_indices[0], f'Quiescent Neuron (a={params.a_rest})')

    # Panel 2c: Oscillatory Neuron Phase Plane
    ax2c = fig.add_subplot(gs_row2[2])
    plot_phase_plane(ax2c, params.a_osc, oscillating_indices[0], f'Oscillatory Neuron (a={params.a_osc})')

    # --- Row 3: Phase and K_ij Evolution ---
    gs_row3 = gs[2].subgridspec(2, 4, wspace=0.4, hspace=0.5)
    
    v_centered = v_hist - params.v_c; w_centered = w_hist - params.w_c
    phi_hist = np.arctan2(w_centered, v_centered)
    
    time_indices = [0, len(time_points) // 3, 2 * len(time_points) // 3, -1]
    time_snapshots = [time_points[idx] for idx in time_indices]
    
    fig.suptitle('Network Dynamics & Plasticity', fontsize=16, y=0.99)
    
    k_axes = [] # Collect axes for the colorbar
    for i, (t_idx, t_snap) in enumerate(zip(time_indices, time_snapshots)):
        # Sub-row 1: Phase circles
        ax_phase = fig.add_subplot(gs_row3[0, i])
        phases = phi_hist[t_idx, :]
        x_coords = np.cos(phases); y_coords = np.sin(phases)
        ax_phase.set_aspect('equal')
        circle = plt.Circle((0, 0), 1, color='k', fill=False, linestyle='--', alpha=0.5); ax_phase.add_artist(circle)
        
        # Color points based on oscillating vs quiescent
        # Draw quiescent nodes first, then oscillating nodes to ensure red nodes are on top
        for j in range(N):
            if j not in oscillating_indices:  # Draw quiescent nodes first
                ax_phase.scatter(x_coords[j], y_coords[j], c=colors[j], s=50, alpha=0.9)
        
        # Draw oscillating nodes last to ensure they're on top
        for j in range(N):
            if j in oscillating_indices:  # Draw oscillating nodes last
                ax_phase.scatter(x_coords[j], y_coords[j], c=colors[j], s=50, alpha=0.9)
            
        mean_vector = np.mean(np.exp(1j * phases))
        ax_phase.arrow(0, 0, np.real(mean_vector), np.imag(mean_vector), head_width=0.08, head_length=0.1, fc='k', ec='k', length_includes_head=True)
        ax_phase.set_title(f't = {t_snap:.0f}'); ax_phase.set_xlim(-1.1, 1.1); ax_phase.set_ylim(-1.1, 1.1)
        if i == 0: ax_phase.set_ylabel('Phase')
        ax_phase.set_xticklabels([]); ax_phase.set_yticklabels([])

        # Sub-row 2: K_ij matrices
        ax_k = fig.add_subplot(gs_row3[1, i])
        k_axes.append(ax_k)
        im_k = ax_k.imshow(K_hist[t_idx], cmap='viridis', interpolation='none', vmin=0.8, vmax=2.0)
        ax_k.set_title(f'K_ij'); ax_k.set_xlabel('Source (j)')
        if i == 0: ax_k.set_ylabel('Target (i)')
        else: ax_k.set_yticklabels([])
    
    fig.colorbar(im_k, ax=k_axes, orientation='horizontal', fraction=0.1, pad=0.2, label='Coupling Strength K_ij')

    # --- Row 4: Time Constant Evolution (τ_i) ---
    ax4 = fig.add_subplot(gs[3])
    for i in range(N):
        linestyle = '-' if i in oscillating_indices else '--'
        ax4.plot(time_points, tau_hist[:, i], color=colors[i], alpha=0.7, linewidth=0.8, linestyle=linestyle)
    
    ax4.axhline(y=params.tau_0, color='red', linestyle='--', alpha=0.8, linewidth=2, label='τ₀ baseline')
    ax4.set_title('Time Constant Evolution (τᵢ)')
    ax4.set_xlabel('Time')
    ax4.set_ylabel('τᵢ')
    ax4.legend()
    ax4.set_xlim(left=0, right=time_points[-1])

    # --- Row 5: Intrinsic Parameter Evolution (a_i) ---
    ax5 = fig.add_subplot(gs[4])
    for i in range(N):
        linestyle = '-' if i in oscillating_indices else '--'
        ax5.plot(time_points, a_hist[:, i], color=colors[i], alpha=0.7, linewidth=0.8, linestyle=linestyle)
    
    ax5.axhline(y=params.a_baseline_osc, color='green', linestyle='--', alpha=0.8, linewidth=2, label='a_osc baseline')
    ax5.axhline(y=params.a_baseline_rest, color='red', linestyle='--', alpha=0.8, linewidth=2, label='a_rest baseline')
    ax5.set_title('Intrinsic Parameter Evolution (aᵢ) - Slow Plasticity')
    ax5.set_xlabel('Time')
    ax5.set_ylabel('aᵢ')
    ax5.legend()
    ax5.set_xlim(left=0, right=time_points[-1])
    ax5.set_ylim(0.3, 1.2)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('fhn_v6_simulation.png', dpi=300, bbox_inches='tight')
    plt.show()

def get_Gr(cwd, atlas_name, sbj_id="fengling"):
    """
    Load gain matrix for converting source activities to sensor space.
    
    Parameters:
    -----------
    cwd : str
        Current working directory
    atlas_name : str
        Atlas name (e.g., "Destrieux")
    sbj_id : str
        Subject ID (default: "fengling")
    
    Returns:
    --------
    Gr : np.ndarray
        Gain matrix (19 x 148) for EEG channels only
    filtered_chn_names : list
        List of EEG channel names (19 channels)
    region_names : list
        List of brain region names (148 regions)
    """
    # Get gain matrix file path
    gain_file = f"{sbj_id}Gain2ROI_{atlas_name}.csv"
    
    # Get channel names
    chn_names_path = f"{cwd}/Chn_names.csv"
    chn_names = pd.read_csv(chn_names_path, header=None).values.flatten()
    
    # Get region names
    region_names_path = f"{cwd}/{sbj_id}Region_names_{atlas_name}.txt"
    region_df = pd.read_csv(region_names_path, header=None, delimiter=',')
    region_names = region_df.iloc[:, 1].values  # Use the second column (region names)
    
    # Read gain matrix CSV file
    Gr_values = pd.read_csv(f"{cwd}/{gain_file}", header=None, delimiter=',').values
    
    # Filter out rows with NaN values (keep only EEG channels)
    not_nan_rows = ~np.any(np.isnan(Gr_values), axis=1)
    Gr_values_clean = Gr_values[not_nan_rows]
    filtered_chn_names = chn_names[not_nan_rows]
    
    # Normalize by maximum absolute value
    Gr_abs_max = np.nanmax(np.abs(Gr_values_clean))
    Gr_normalized = Gr_values_clean / Gr_abs_max
    
    print(f"Gain matrix shape: {Gr_normalized.shape}")
    print(f"Number of EEG channels: {len(filtered_chn_names)}")
    print(f"Number of brain regions: {len(region_names)}")
    print(f"EEG channels: {filtered_chn_names}")
    
    return Gr_normalized, filtered_chn_names, region_names

def simulate_electrode_activity(source_activity, Gr):
    """
    Convert source space activity to electrode space using gain matrix.
    
    Parameters:
    -----------
    source_activity : np.ndarray
        Source activity matrix (148 x time_points)
    Gr : np.ndarray
        Gain matrix (19 x 148)
    
    Returns:
    --------
    electrode_activity : np.ndarray
        Simulated electrode activity (19 x time_points)
    """
    # Gr @ source_activity: (19 x 148) @ (148 x time_points) = (19 x time_points)
    electrode_activity = Gr @ source_activity
    return electrode_activity

def plot_electrode_activity(electrode_activity, channel_names, time_array, 
                          title="Simulated EEG Activity", save_path=None):
    """
    Plot the simulated electrode space activity, organized by brain regions.
    
    Parameters:
    -----------
    electrode_activity : np.ndarray
        Electrode activity (19 x time_points)
    channel_names : list
        List of channel names
    time_array : np.ndarray
        Time points
    title : str
        Plot title
    save_path : str
        Path to save the plot (optional)
    """
    # Define channel groups by brain regions
    left_channels = ['Fp1', 'F3', 'C3', 'P3', 'F7', 'T3', 'T5', 'O1']
    middle_channels = ['Fz', 'Cz', 'Pz'] 
    right_channels = ['Fp2', 'F4', 'C4', 'P4', 'F8', 'T4', 'T6', 'O2']
    
    # Define colors for each brain region
    colors = {'left': '#1f77b4', 'middle': '#2ca02c', 'right': '#ff7f0e'}
    
    fig, ax = plt.subplots(figsize=(16, 12))
    offset, yticks, yticklabels = 0, [], []
    CHANNEL_SPACING = np.max(np.abs(electrode_activity)) * 1.5  # Reduced spacing for better visibility
    
    def plot_channel_group(std_ch_names, color):
        nonlocal offset
        for ch_name in std_ch_names:
            if ch_name in channel_names:
                ch_idx = np.where(channel_names == ch_name)[0][0]  # Use numpy where instead of list index
                y_data = electrode_activity[ch_idx, :] + offset
                ax.plot(time_array, y_data, linewidth=0.8, color=color)
                yticks.append(offset)
                yticklabels.append(ch_name)
                offset -= CHANNEL_SPACING
    
    # Plot channels in order: left, middle, right
    plot_channel_group(left_channels, colors['left'])
    plot_channel_group(middle_channels, colors['middle'])
    plot_channel_group(right_channels, colors['right'])
    
    # Customize plot
    ax.set_ylim(offset + CHANNEL_SPACING * 0.5, CHANNEL_SPACING * 0.5)
    ax.set_xlim(time_array[0], time_array[-1])
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Channels')
    ax.set_title(title)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.6)
    
    # Add scale bars
    x_scale_bar = time_array[-1] - time_array[-1] * 0.1
    y_scale_bar = offset + CHANNEL_SPACING * 0.5
    scale_time = time_array[-1] * 0.05  # 5% of total time for scale bar
    scale_amplitude = CHANNEL_SPACING * 0.3  # 30% of channel spacing for amplitude scale
    
    ax.plot([x_scale_bar, x_scale_bar + scale_time], [y_scale_bar, y_scale_bar], 'k-', linewidth=2)
    ax.plot([x_scale_bar, x_scale_bar], [y_scale_bar, y_scale_bar + scale_amplitude], 'k-', linewidth=2)
    ax.text(x_scale_bar + scale_time/2, y_scale_bar - CHANNEL_SPACING * 0.2, f'{scale_time:.0f} ms', ha='center')
    ax.text(x_scale_bar - time_array[-1] * 0.01, y_scale_bar + scale_amplitude/2, f'{scale_amplitude:.1f}', va='center', ha='right', rotation=90)
    
    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Adjust layout
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    return fig, ax

def analyze_and_plot_band_energy(electrode_activity, time_points, channel_names):
    """
    分析并绘制每个频带的希尔伯特能量，按脑区分组排列通道。
    此版本统一了颜色条，并且只显示通道的能量激活。

    参数:
    - electrode_activity: np.ndarray, 模拟的EEG数据 (channels x time)
    - time_points: np.ndarray, 时间点数组
    - channel_names: list, 通道名称列表
    """
    # 定义频带 - 只保留一个频带
    BANDS = {
        'Slow Wave': (0.5, 4)
    }
    
    # 定义通道分组
    left_channels = ['Fp1', 'F3', 'C3', 'P3', 'F7', 'T3', 'T5', 'O1']
    middle_channels = ['Fz', 'Cz', 'Pz'] 
    right_channels = ['Fp2', 'F4', 'C4', 'P4', 'F8', 'T4', 'T6', 'O2']
    
    # 重新排列通道顺序：左脑、中线、右脑
    ordered_channels = []
    ordered_indices = []
    
    for ch_name in left_channels + middle_channels + right_channels:
        if ch_name in channel_names:
            ch_idx = np.where(channel_names == ch_name)[0][0]  # Use numpy where instead of list index
            ordered_channels.append(ch_name)
            ordered_indices.append(ch_idx)
    
    # 重新排列电极活动数据
    electrode_activity_ordered = electrode_activity[ordered_indices, :]
    
    sfreq = 1 / (time_points[1] - time_points[0]) if len(time_points) > 1 else 1000
    n_bands = len(BANDS)
    
    def filter_and_hilbert(data, sfreq, band):
        """对数据进行带通滤波并应用希尔伯特变换。"""
        low, high = band
        if high >= sfreq / 2: high = sfreq / 2 - 1 
        if low >= high: low = high - 1
        nyquist = 0.5 * sfreq
        b, a = butter(4, [low/nyquist, high/nyquist], btype='band')
        filtered_data = filtfilt(b, a, data, axis=-1)
        return np.abs(hilbert(filtered_data, axis=-1))

    # 1. 预计算所有能量包络以统一颜色条
    energy_envelopes = {
        band_name: filter_and_hilbert(electrode_activity_ordered, sfreq, freqs)
        for band_name, freqs in BANDS.items()
    }
    
    # 2. 找到全局的最小和最大能量值
    global_min = min(np.min(env) for env in energy_envelopes.values())
    global_max = max(np.max(env) for env in energy_envelopes.values())

    fig, axes = plt.subplots(n_bands, 1, figsize=(20, 5 * n_bands), sharex=True)
    # Handle case when there's only one subplot
    if n_bands == 1:
        axes = [axes]
    fig.suptitle('Simulated EEG Hilbert Energy Envelope by Frequency Band', fontsize=20, y=0.98)

    for i, (band_name, band_freqs) in enumerate(BANDS.items()):
        ax = axes[i]
        energy_envelope = energy_envelopes[band_name]
        
        # 使用统一的 vmin 和 vmax 绘制热图
        im = ax.imshow(energy_envelope, 
                       aspect='auto',
                       extent=[time_points[0], time_points[-1], len(ordered_channels)-0.5, -0.5],
                       cmap='viridis',
                       vmin=global_min,
                       vmax=global_max)
        
        ax.set_yticks(range(len(ordered_channels)))
        ax.set_yticklabels(ordered_channels)
        ax.set_ylabel('Channels')
        ax.set_title(f'{band_name} Band ({band_freqs[0]}-{band_freqs[1]} Hz)')
        
    # 为整个图添加一个统一的颜色条
    fig.colorbar(im, ax=axes, label='Hilbert Energy', pad=0.01, aspect=40)
        
    axes[-1].set_xlabel('Time (ms)')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('fhn_eeg_bands_analysis_v2.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    time_points, history, params, oscillating_indices, region_names = run_simulation()
    # Load region names again to get full names for color coding
    region_names_full = load_region_names('fenglingRegion_names_Destrieux.txt')[1]
    plot_results(time_points, history, params, oscillating_indices, region_names, region_names_full)
    
    # Load gain matrix and simulate electrode activity
    print("\n" + "="*50)
    print("SIMULATING EEG ELECTRODE ACTIVITY")
    print("="*50)
    
    cwd = "."  # Current directory
    atlas_name = "Destrieux"
    
    # Load gain matrix
    Gr, channel_names, region_names = get_Gr(cwd, atlas_name)
    
    # Get source activity (v values from simulation)
    # Extract v values from history: first N columns are v values
    N = params.N
    v_hist = history[:, 0:N]  # Shape: (time_points, 148)
    source_activity = v_hist.T  # Transpose to get (148, time_points)
    
    # Simulate electrode activity
    electrode_activity = simulate_electrode_activity(source_activity, Gr)
    
    print(f"\nSource activity shape: {source_activity.shape}")
    print(f"Electrode activity shape: {electrode_activity.shape}")
    
    # Plot electrode activity
    plot_electrode_activity(
        electrode_activity=electrode_activity,
        channel_names=channel_names,
        time_array=time_points,
        title="Simulated EEG Activity (19 Channels)",
        save_path="fhn_eeg_simulation.png"
    )
    
    # Analyze and plot band energy
    print("\n" + "="*50)
    print("ANALYZING AND PLOTTING EEG BAND ENERGY")
    print("="*50)
    analyze_and_plot_band_energy(electrode_activity, time_points, channel_names)
    
    plt.show() 