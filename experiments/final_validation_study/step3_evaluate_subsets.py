import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import OUTPUT_DIR, SEEDS, DELAYS, NETWORKS, SCORING_WEIGHTS, TRAIN_SPLIT
from experiments.dx_online.rls_readouts import PolynomialRLS

def score_electrodes(df):
    w = SCORING_WEIGHTS
    cols = ['MI_in', 'MI_out', 'Temporal_MI', 'Lagged_MI', 'Topo_degree', 'Redundancy']
    normed = pd.DataFrame(index=df.index)
    for c in cols:
        lo, hi = df[c].min(), df[c].max()
        normed[c] = (df[c] - lo) / (hi - lo) if hi > lo else 0.0
    return (w[0]*normed['MI_in'] + w[1]*normed['MI_out'] + w[2]*normed['Temporal_MI'] +
            w[3]*normed['Lagged_MI'] + w[4]*normed['Topo_degree'] - w[5]*normed['Redundancy'])

if __name__ == "__main__":
    results = []
    
    for seed in SEEDS:
        for net_name, (wires, lx, ly, disp, electrodes) in NETWORKS.items():
            for delay in DELAYS:
                print(f"Evaluating subsets: {net_name} | Seed {seed} | Delay {delay}")
                df = pd.read_csv(OUTPUT_DIR / f'metrics_{net_name}_s{seed}_tau{delay}.csv')
                df['IT_Score'] = score_electrodes(df)
                df.to_csv(OUTPUT_DIR / f'scored_{net_name}_s{seed}_tau{delay}.csv', index=False)
                
                raw = np.load(OUTPUT_DIR / f'raw_{net_name}_s{seed}_tau{delay}.npy')
                tgt = np.load(OUTPUT_DIR / f'target_tau{delay}.npy')
                
                split = int(len(raw) * TRAIN_SPLIT)
                X_tr, X_te = raw[:split], raw[split:]
                Y_tr, Y_te = tgt[:split], tgt[split:]
                
                k_vals = [5, 8, 16] if electrodes == 16 else [5, 8, 16, 32, 64]
                
                methods = {
                    'Degree': lambda k: df.nlargest(k, 'Topo_degree')['electrode_idx'].tolist(),
                    'Variance': lambda k: df.nlargest(k, 'Variance')['electrode_idx'].tolist(),
                    'MI_out': lambda k: df.nlargest(k, 'MI_out')['electrode_idx'].tolist(),
                    'IT-Full': lambda k: df.nlargest(k, 'IT_Score')['electrode_idx'].tolist(),
                }
                
                for k in k_vals:
                    # Deterministic methods
                    for m_name, m_func in methods.items():
                        idx_list = m_func(k)
                        model = PolynomialRLS(n_electrodes=k, degree=2)
                        for x, y in zip(X_tr[:, idx_list], Y_tr):
                            model.update(x, y)
                        acc = model.evaluate(X_te[:, idx_list], Y_te)
                        results.append({
                            'Seed': seed, 'NetworkSize': electrodes, 'Delay': delay,
                            'Method': m_name, 'k': k, 'Accuracy': acc, 'Indices': str(idx_list)
                        })
                    
                    # Random method (10 trials)
                    rand_accs = []
                    for trial in range(10):
                        np.random.seed(seed + trial)
                        idx_list = np.random.choice(electrodes, k, replace=False).tolist()
                        model = PolynomialRLS(n_electrodes=k, degree=2)
                        for x, y in zip(X_tr[:, idx_list], Y_tr):
                            model.update(x, y)
                        rand_accs.append(model.evaluate(X_te[:, idx_list], Y_te))
                    
                    results.append({
                        'Seed': seed, 'NetworkSize': electrodes, 'Delay': delay,
                        'Method': 'Random', 'k': k, 'Accuracy': np.mean(rand_accs), 
                        'StdDev': np.std(rand_accs), 'Indices': 'random'
                    })
                    
    pd.DataFrame(results).to_csv(OUTPUT_DIR / 'performance_results.csv', index=False)
