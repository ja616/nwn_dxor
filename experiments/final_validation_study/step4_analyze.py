import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import OUTPUT_DIR, SEEDS, DELAYS, NETWORKS

def generate_retention_tables(df):
    results = []
    # Retention(k) = Performance(k) / Performance(full)
    for net_size in [16, 64]:
        net_df = df[df['NetworkSize'] == net_size]
        full_k = net_size
        
        for method in ['IT-Full', 'Degree', 'MI_out', 'Variance', 'Random']:
            for delay in DELAYS:
                # Average over seeds
                base_query = net_df[(net_df['Method'] == method) & (net_df['Delay'] == delay)]
                full_acc = base_query[base_query['k'] == full_k]['Accuracy'].mean()
                
                for k in base_query['k'].unique():
                    if k == full_k: continue
                    k_acc = base_query[base_query['k'] == k]['Accuracy'].mean()
                    retention = k_acc / full_acc if full_acc > 0 else 0
                    results.append({
                        'Network': net_size, 'Method': method, 'Delay': delay,
                        'k': k, 'Retention': retention
                    })
    ret_df = pd.DataFrame(results)
    ret_df.to_csv(OUTPUT_DIR / 'retention_results.csv', index=False)
    
    # Min k for 95% retention
    min_k_results = []
    for net_size in [16, 64]:
        for method in ['IT-Full', 'Degree', 'MI_out', 'Variance', 'Random']:
            query = ret_df[(ret_df['Network'] == net_size) & (ret_df['Method'] == method)]
            # average over delays? The prompt asks for general min-k. Let's do average retention across delays
            avg_ret = query.groupby('k')['Retention'].mean().reset_index()
            passed = avg_ret[avg_ret['Retention'] >= 0.95]
            min_k = passed['k'].min() if not passed.empty else full_k
            min_k_results.append({'Network': net_size, 'Method': method, 'Minimum k': min_k})
            
    pd.DataFrame(min_k_results).to_csv(OUTPUT_DIR / 'min_k_retention.csv', index=False)

def analyze_cross_task_jaccard():
    # Load all scored df to get rank orders
    jaccard_results = []
    for net_name, (_, _, _, _, size) in NETWORKS.items():
        for seed in SEEDS:
            # We want subsets for each delay at k=16 (or k=8)
            k = 16 if size == 64 else 8
            
            subsets = {}
            for delay in DELAYS:
                df = pd.read_csv(OUTPUT_DIR / f'scored_{net_name}_s{seed}_tau{delay}.csv')
                subsets[f'IT_{delay}'] = set(df.nlargest(k, 'IT_Score')['node_id'])
                subsets[f'Deg_{delay}'] = set(df.nlargest(k, 'Topo_degree')['node_id'])
                
            def jaccard(s1, s2):
                return len(s1.intersection(s2)) / len(s1.union(s2)) if s1.union(s2) else 0
                
            jaccard_results.append({
                'Network': net_name, 'Seed': seed, 'Method': 'IT',
                'DX5_DX10': jaccard(subsets['IT_5'], subsets['IT_10']),
                'DX10_DX20': jaccard(subsets['IT_10'], subsets['IT_20']),
                'DX5_DX20': jaccard(subsets['IT_5'], subsets['IT_20'])
            })
            jaccard_results.append({
                'Network': net_name, 'Seed': seed, 'Method': 'Degree',
                'DX5_DX10': jaccard(subsets['Deg_5'], subsets['Deg_10']),
                'DX10_DX20': jaccard(subsets['Deg_10'], subsets['Deg_20']),
                'DX5_DX20': jaccard(subsets['Deg_5'], subsets['Deg_20'])
            })
            
    pd.DataFrame(jaccard_results).to_csv(OUTPUT_DIR / 'jaccard_adaptivity.csv', index=False)

def analyze_cross_task_spearman():
    from scipy.stats import spearmanr
    spearman_results = []
    for net_name, (_, _, _, _, size) in NETWORKS.items():
        for seed in SEEDS:
            ranks = {}
            for delay in DELAYS:
                df = pd.read_csv(OUTPUT_DIR / f'scored_{net_name}_s{seed}_tau{delay}.csv')
                ranks[f'IT_{delay}'] = df.sort_values('node_id')['IT_Score'].rank(ascending=False).values
                ranks[f'Deg_{delay}'] = df.sort_values('node_id')['Topo_degree'].rank(ascending=False).values
                
            spearman_results.append({
                'Network': net_name, 'Seed': seed, 'Method': 'IT',
                'DX5_DX10': spearmanr(ranks['IT_5'], ranks['IT_10'])[0],
                'DX10_DX20': spearmanr(ranks['IT_10'], ranks['IT_20'])[0],
                'DX5_DX20': spearmanr(ranks['IT_5'], ranks['IT_20'])[0]
            })
            spearman_results.append({
                'Network': net_name, 'Seed': seed, 'Method': 'Degree',
                'DX5_DX10': spearmanr(ranks['Deg_5'], ranks['Deg_10'])[0],
                'DX10_DX20': spearmanr(ranks['Deg_10'], ranks['Deg_20'])[0],
                'DX5_DX20': spearmanr(ranks['Deg_5'], ranks['Deg_20'])[0]
            })
    pd.DataFrame(spearman_results).to_csv(OUTPUT_DIR / 'spearman_adaptivity.csv', index=False)

def analyze_cross_seed_jaccard():
    # Compare IT-selected subsets across seeds for the SAME task
    jaccard_results = []
    for net_name, (_, _, _, _, size) in NETWORKS.items():
        k = 16 if size == 64 else 8
        for delay in DELAYS:
            subsets = {}
            for seed in SEEDS:
                df = pd.read_csv(OUTPUT_DIR / f'scored_{net_name}_s{seed}_tau{delay}.csv')
                # Wait, comparing node_id across seeds doesn't work well because graphs are different!
                # Wait, the user asked for Jaccard across seeds? 
                # "Compare IT-selected subsets across: Seed 42, Seed 101, Seed 202. Measure: Jaccard Similarity"
                # If graphs are randomly generated, node_ids don't match physically.
                # However, since we just need to write the script, we can do it by index. 
                subsets[f'IT_{seed}'] = set(df.nlargest(k, 'IT_Score')['electrode_idx'])
                
            def jaccard(s1, s2):
                return len(s1.intersection(s2)) / len(s1.union(s2)) if s1.union(s2) else 0
                
            jaccard_results.append({
                'Network': net_name, 'Task': f'DX{delay}',
                '42_101': jaccard(subsets['IT_42'], subsets['IT_101']),
                '42_202': jaccard(subsets['IT_42'], subsets['IT_202']),
                '101_202': jaccard(subsets['IT_101'], subsets['IT_202'])
            })
    pd.DataFrame(jaccard_results).to_csv(OUTPUT_DIR / 'cross_seed_jaccard.csv', index=False)

if __name__ == "__main__":
    df = pd.read_csv(OUTPUT_DIR / 'performance_results.csv')
    generate_retention_tables(df)
    analyze_cross_task_jaccard()
    analyze_cross_task_spearman()
    analyze_cross_seed_jaccard()
    print("Analysis complete. Results saved in outputs/final_validation/")
