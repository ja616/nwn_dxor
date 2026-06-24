import sys, json, pickle
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from sklearn.feature_selection import mutual_info_regression

sys.path.append(str(Path(__file__).resolve().parents[2]))
from core.network import nn2nx
from config import OUTPUT_DIR, SEEDS, DELAYS, NETWORKS, TRAIN_SPLIT, LAG_SET

def _mi(x, y):
    if x.ndim == 1: x = x.reshape(-1, 1)
    return float(mutual_info_regression(x, y, discrete_features=False, random_state=42)[0])

def _max_lag_mi(x, y, lags):
    return max([0.0] + [_mi(x[:-lag], y[lag:]) for lag in lags if lag < len(x)])

if __name__ == "__main__":
    for seed in SEEDS:
        for net_name, (wires, lx, ly, disp, electrodes) in NETWORKS.items():
            with open(OUTPUT_DIR / f'network_{net_name}_s{seed}.pkl', 'rb') as f:
                network = pickle.load(f)
            G = nn2nx(network)
            deg_cent = nx.degree_centrality(G)
            bet_cent = nx.betweenness_centrality(G, k=min(100, len(G)))
            
            with open(OUTPUT_DIR / f'mapping_{net_name}_s{seed}.json', 'r') as f:
                mapping = json.load(f)
            idx_to_node = {v: int(k) for k, v in mapping.items()}
            
            for delay in DELAYS:
                print(f"Computing metrics: {net_name} | Seed {seed} | Delay {delay}")
                raw = np.load(OUTPUT_DIR / f'raw_{net_name}_s{seed}_tau{delay}.npy')
                A = np.load(OUTPUT_DIR / f'input_A_tau{delay}.npy')
                B = np.load(OUTPUT_DIR / f'input_B_tau{delay}.npy')
                tgt = np.load(OUTPUT_DIR / f'target_tau{delay}.npy')
                
                split = int(len(raw) * TRAIN_SPLIT)
                raw_tr = raw[:split]
                tgt_tr = tgt[:split]
                
                # Precompute redundancy
                red_map = {}
                for i in range(electrodes):
                    mis = [_mi(raw_tr[:, i], raw_tr[:, j]) for j in range(electrodes) if i != j]
                    red_map[i] = float(np.mean(mis)) if mis else 0.0
                
                rows = []
                for i in range(electrodes):
                    sig = raw_tr[:, i]
                    node_id = idx_to_node[i]
                    
                    rows.append({
                        'electrode_idx': i,
                        'node_id': node_id,
                        'MI_in': _mi(A[:split], sig) + _mi(B[:split], sig),
                        'MI_out': _mi(sig, tgt_tr),
                        'Temporal_MI': _max_lag_mi(sig, sig, LAG_SET),
                        'Lagged_MI': _max_lag_mi(sig, tgt_tr, LAG_SET),
                        'Topo_degree': deg_cent.get(node_id, 0.0),
                        'Topo_betweenness': bet_cent.get(node_id, 0.0),
                        'Redundancy': red_map[i],
                        'Variance': np.var(sig)
                    })
                
                pd.DataFrame(rows).to_csv(OUTPUT_DIR / f'metrics_{net_name}_s{seed}_tau{delay}.csv', index=False)
