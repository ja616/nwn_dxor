import sys, json, pickle
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import spearmanr

sys.path.append(str(Path(__file__).resolve().parents[2]))
from core.network import nn2nx
from experiments.dx_online.rls_readouts import PolynomialRLS
from experiments.final_validation_study.config import OUTPUT_DIR, DELAYS, NETWORKS, TRAIN_SPLIT, LAG_SET, SCORING_WEIGHTS

def _mi(x, y):
    if x.ndim == 1: x = x.reshape(-1, 1)
    return float(mutual_info_regression(x, y, discrete_features=False, random_state=42)[0])

def _max_lag_mi(x, y, lags):
    return max([0.0] + [_mi(x[:-lag], y[lag:]) for lag in lags if lag < len(x)])

def score_electrodes(df):
    w = SCORING_WEIGHTS
    cols = ['MI_in', 'MI_out', 'Temporal_MI', 'Lagged_MI', 'Topo_degree', 'Redundancy']
    normed = pd.DataFrame(index=df.index)
    for c in cols:
        lo, hi = df[c].min(), df[c].max()
        normed[c] = (df[c] - lo) / (hi - lo) if hi > lo else 0.0
    return (w[0]*normed['MI_in'] + w[1]*normed['MI_out'] + w[2]*normed['Temporal_MI'] +
            w[3]*normed['Lagged_MI'] + w[4]*normed['Topo_degree'] - w[5]*normed['Redundancy'])

from joblib import Parallel, delayed

def _train_eval(idx_list, k, X_tr, Y_tr, X_te, Y_te):
    model = PolynomialRLS(n_electrodes=k, degree=2)
    for x, y in zip(X_tr[:, idx_list], Y_tr):
        model.update(x, y)
    return model.evaluate(X_te[:, idx_list], Y_te)

def run_seed42_pipeline():
    seed = 42
    results = []
    
    # --- STEP 2 & 3: COMPUTE METRICS & EVALUATE SUBSETS ---
    for net_name, (wires, lx, ly, disp, electrodes) in NETWORKS.items():
        print(f"\nProcessing Network: {net_name} (Seed {seed})")
        
        # Load topology
        with open(OUTPUT_DIR / f'network_{net_name}_s{seed}.pkl', 'rb') as f:
            network = pickle.load(f)
        G = nn2nx(network)
        deg_cent = nx.degree_centrality(G)
        bet_cent = nx.betweenness_centrality(G, k=min(100, len(G)))
        
        with open(OUTPUT_DIR / f'mapping_{net_name}_s{seed}.json', 'r') as f:
            mapping = json.load(f)
        idx_to_node = {v: int(k) for k, v in mapping.items()}
        
        for delay in DELAYS:
            print(f"  -> Task: DX tau={delay}")
            raw = np.load(OUTPUT_DIR / f'raw_{net_name}_s{seed}_tau{delay}.npy')
            A = np.load(OUTPUT_DIR / f'input_A_tau{delay}.npy')
            B = np.load(OUTPUT_DIR / f'input_B_tau{delay}.npy')
            tgt = np.load(OUTPUT_DIR / f'target_tau{delay}.npy')
            
            split = int(len(raw) * TRAIN_SPLIT)
            raw_tr = raw[:split]
            tgt_tr = tgt[:split]
            
            df_path = OUTPUT_DIR / f'scored_{net_name}_s{seed}_tau{delay}.csv'
            if df_path.exists():
                df = pd.read_csv(df_path)
            else:
                # Compute Redundancy
                red_map = {}
                for i in range(electrodes):
                    mis = [_mi(raw_tr[:, i], raw_tr[:, j]) for j in range(electrodes) if i != j]
                    red_map[i] = float(np.mean(mis)) if mis else 0.0
                
                # Compute Metrics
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
                
                df = pd.DataFrame(rows)
                df['IT_Score'] = score_electrodes(df)
                df.to_csv(df_path, index=False)
            
            # Evaluate Subsets
            X_tr, X_te = raw[:split], raw[split:]
            Y_tr, Y_te = tgt[:split], tgt[split:]
            
            k_vals = [5, 8, 16] if electrodes == 16 else [5, 8, 16, 32, 64]
            methods = {
                'Degree': lambda k: df.nlargest(k, 'Topo_degree')['electrode_idx'].tolist(),
                'Variance': lambda k: df.nlargest(k, 'Variance')['electrode_idx'].tolist(),
                'MI_out': lambda k: df.nlargest(k, 'MI_out')['electrode_idx'].tolist(),
                'IT-Full': lambda k: df.nlargest(k, 'IT_Score')['electrode_idx'].tolist(),
            }
            
            tasks = []
            for k in k_vals:
                for m_name, m_func in methods.items():
                    tasks.append((m_name, k, m_func(k)))
                
                for trial in range(10):
                    np.random.seed(seed + trial)
                    idx_list = np.random.choice(electrodes, k, replace=False).tolist()
                    tasks.append(('Random', k, idx_list))
                    
            res_list = Parallel(n_jobs=-1)(delayed(_train_eval)(idx, k, X_tr, Y_tr, X_te, Y_te) for m, k, idx in tasks)
            
            idx_res = 0
            for k in k_vals:
                for m_name in methods.keys():
                    acc = res_list[idx_res]
                    idx_res += 1
                    results.append({
                        'Network': net_name, 'NetworkSize': electrodes, 'Delay': delay,
                        'Method': m_name, 'k': k, 'Accuracy': acc
                    })
                
                rand_accs = []
                for trial in range(10):
                    rand_accs.append(res_list[idx_res])
                    idx_res += 1
                results.append({
                    'Network': net_name, 'NetworkSize': electrodes, 'Delay': delay,
                    'Method': 'Random', 'k': k, 'Accuracy': np.mean(rand_accs)
                })
                
    perf_df = pd.DataFrame(results)
    perf_df.to_csv(OUTPUT_DIR / 'seed42_performance.csv', index=False)
    print("\n--- Evaluation Complete. Generating Analysis Tables ---")
    
    # --- STEP 4: ANALYZE ---
    
    # 1. Retention Tables & 2. Min-k for 95% Retention
    ret_results, min_k_results = [], []
    for net_size, net_name in [(16, 'Standard'), (64, 'Large')]:
        net_df = perf_df[perf_df['NetworkSize'] == net_size]
        full_k = net_size
        for method in ['IT-Full', 'Degree', 'MI_out', 'Variance', 'Random']:
            for delay in DELAYS:
                query = net_df[(net_df['Method'] == method) & (net_df['Delay'] == delay)]
                if query.empty: continue
                full_acc = query[query['k'] == full_k]['Accuracy'].mean()
                
                for k in query['k'].unique():
                    if k == full_k: continue
                    k_acc = query[query['k'] == k]['Accuracy'].mean()
                    ret = k_acc / full_acc if full_acc > 0 else 0
                    ret_results.append({'Network': net_name, 'Method': method, 'Delay': delay, 'k': k, 'Retention': ret})
            
            # Min k over delays
            avg_ret = pd.DataFrame(ret_results)
            avg_ret_q = avg_ret[(avg_ret['Network'] == net_name) & (avg_ret['Method'] == method)]
            if not avg_ret_q.empty:
                mean_ret = avg_ret_q.groupby('k')['Retention'].mean().reset_index()
                passed = mean_ret[mean_ret['Retention'] >= 0.95]
                min_k = passed['k'].min() if not passed.empty else full_k
                min_k_results.append({'Network': net_name, 'Method': method, 'Minimum k': min_k})
                
    pd.DataFrame(ret_results).to_csv(OUTPUT_DIR / 'seed42_retention.csv', index=False)
    pd.DataFrame(min_k_results).to_csv(OUTPUT_DIR / 'seed42_min_k.csv', index=False)
    
    # 3. Jaccard Overlap Across Delays & Spearman Rank Correlation
    jaccard_results, spearman_results = [], []
    for net_name, (_, _, _, _, size) in NETWORKS.items():
        k = 16 if size == 64 else 8
        subsets, ranks = {}, {}
        for delay in DELAYS:
            df = pd.read_csv(OUTPUT_DIR / f'scored_{net_name}_s{seed}_tau{delay}.csv')
            subsets[f'IT_{delay}'] = set(df.nlargest(k, 'IT_Score')['node_id'])
            subsets[f'Deg_{delay}'] = set(df.nlargest(k, 'Topo_degree')['node_id'])
            ranks[f'IT_{delay}'] = df.sort_values('node_id')['IT_Score'].rank(ascending=False).values
            ranks[f'Deg_{delay}'] = df.sort_values('node_id')['Topo_degree'].rank(ascending=False).values
            
        def jacc(s1, s2): return len(s1.intersection(s2)) / len(s1.union(s2)) if s1.union(s2) else 0
        
        for method, pfx in [('IT', 'IT'), ('Degree', 'Deg')]:
            jaccard_results.append({
                'Network': net_name, 'Method': method,
                'DX5_DX10': jacc(subsets[f'{pfx}_5'], subsets[f'{pfx}_10']),
                'DX10_DX20': jacc(subsets[f'{pfx}_10'], subsets[f'{pfx}_20']),
                'DX5_DX20': jacc(subsets[f'{pfx}_5'], subsets[f'{pfx}_20'])
            })
            spearman_results.append({
                'Network': net_name, 'Method': method,
                'DX5_DX10': spearmanr(ranks[f'{pfx}_5'], ranks[f'{pfx}_10'])[0],
                'DX10_DX20': spearmanr(ranks[f'{pfx}_10'], ranks[f'{pfx}_20'])[0],
                'DX5_DX20': spearmanr(ranks[f'{pfx}_5'], ranks[f'{pfx}_20'])[0]
            })
            
    pd.DataFrame(jaccard_results).to_csv(OUTPUT_DIR / 'seed42_jaccard_overlap.csv', index=False)
    pd.DataFrame(spearman_results).to_csv(OUTPUT_DIR / 'seed42_spearman_rank.csv', index=False)
    
    # 4. IT vs Degree Correlation (Structural vs Computational)
    struct_comp = []
    for net_name in NETWORKS.keys():
        for delay in DELAYS:
            df = pd.read_csv(OUTPUT_DIR / f'scored_{net_name}_s{seed}_tau{delay}.csv')
            it_ranks = df.sort_values('node_id')['IT_Score'].rank(ascending=False).values
            deg_ranks = df.sort_values('node_id')['Topo_degree'].rank(ascending=False).values
            corr = spearmanr(it_ranks, deg_ranks)[0]
            struct_comp.append({'Network': net_name, 'Delay': delay, 'IT_vs_Degree_Spearman': corr})
    pd.DataFrame(struct_comp).to_csv(OUTPUT_DIR / 'seed42_structural_vs_computational.csv', index=False)

    print("\n[SUCCESS] Seed 42 Analysis complete. Results saved in outputs/final_validation/")

if __name__ == "__main__":
    run_seed42_pipeline()
