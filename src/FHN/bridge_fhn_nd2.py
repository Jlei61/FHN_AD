import sys
import os
import json
import numpy as np
import pandas as pd

# Add project root to path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

try:
    from src.FHN.fhn_adaptive_network import run_simulation
except ImportError:
    # Fallback if run directly from some other location
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
    from src.FHN.fhn_adaptive_network import run_simulation

def main():
    # Run simulation
    print("Running FHN simulation...")
    # Note: This runs the full simulation which might take a moment
    time_points, history, params, oscillating_indices, region_names = run_simulation()
    
    # Extract data
    N = params.N
    v = history[:, 0:N]       # Node activity (Variable 1)
    w = history[:, N:2*N]     # Recovery variable (Variable 2)
    dt = params.dt
    
    # Compute derivatives (Forward difference: (x[t+1] - x[t])/dt)
    dx = np.diff(v, axis=0) / dt
    dy = np.diff(w, axis=0) / dt
    
    # Inputs align with derivatives (x[t] predicts dx[t])
    v_in = v[:-1]
    w_in = w[:-1]
    
    # Structural Connectivity
    # FHN: v_delayed = SC @ v => SC[i, j] is weight from j to i (j->i)
    SC = params.SC
    
    # ND2 expects A[i, j] to mean connection i->j (source->target)
    # because G is generated via np.nonzero(A) -> (rows, cols)
    # and 'aggr' aggregates into G[:, 1] (cols).
    # So we need A = SC.T
    A_nd2 = (SC.T > 0).astype(int)
    
    # Generate G and Edge Weights
    # sources (j), targets (i)
    sources_j, targets_i = np.nonzero(A_nd2)
    
    # Construct G: (E, 2) -> [[source, target], ...]
    G = np.stack([sources_j, targets_i], axis=1)
    
    # Extract weights corresponding to these edges
    # SC[target, source] contains the weight
    weights = SC[targets_i, sources_j]
    
    # Prepare JSON structure
    # "e1" will carry the edge weights
    data = {
        "A": A_nd2.tolist(),
        "G": G.tolist(),
        "x": v_in.tolist(),
        "y": w_in.tolist(),
        "dx": dx.tolist(),
        "dy": dy.tolist(),
        "e1": weights.reshape(1, -1).tolist() # (1, E)
    }
    
    output_path = os.path.join("nd2", "data", "synthetic", "FHN_AN.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Saving data to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(data, f)
    
    print("Done.")
    print(f"Data stats: N={N}, T={len(v_in)}, E={len(weights)}")
    print("\nTo run inference, you will need to use a modified search.py that supports edge features.")
    print("Proposed command:")
    print(f"python nd2/search.py --data {output_path} --vars x y --edge_vars e1 --target_var dx --name FHN_Inference")

if __name__ == "__main__":
    main()

