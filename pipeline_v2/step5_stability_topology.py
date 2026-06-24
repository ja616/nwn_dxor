"""
Pipeline V2 -- Step 5: Selection Stability & Topology Analysis
===============================================================
5a) Selection Stability:
    Add Gaussian noise to signals BEFORE metric computation.
    Re-select electrodes. Measure Jaccard overlap with original.

5b) Topology Analysis:
    Compute betweenness centrality for all nodes.
    Report mean centrality for selected electrodes vs baseline.
"""
import sys, json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from sklearn.feature_selection import mutual_info_regression

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pipeline_v2.config import (
    TASKS, OUTPUT_DIR, NETWORK_PKL, ELECTRODE_MAP_JSON,
    TRAIN_SPLIT, LAG_SET, SCORING_WEIGHTS, TOP_K,
    STABILITY_NOISE_LEVELS, STABILITY_TRIALS, RANDOM_SEED
)
from pipeline_v2.step2_select_electrodes import score_electrodes
from core.io_utils import load_npy, load_pickle, load_json, ensure_dir
from core.network import nn2nx


# ── helpers (same as step1) ──────────────────────────────────────
def _mi(x, y):
    if x.ndim == 1: x = x.reshape(-1, 1)
    return float(mutual_info_regression(x, y, discrete_features=False, random_state=42)[0])

def _max_lag_mi(x, y, lags):
    best = 0.0
    for lag in lags:
        if lag >= len(x): continue
        val = _mi(x[:-lag], y[lag:])
        if val > best: best = val
    return best


def _jaccard(set_a, set_b):
    a, b = set(set_a), set(set_b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


# ── 5a: Selection Stability ─────────────────────────────────────
def test_selection_stability():
    print("=" * 60)
    print("STEP 5a -- Selection Stability")
    print("=" * 60)

    mapping = load_json(ELECTRODE_MAP_JSON)
    idx_to_node = {v: k for k, v in mapping.items()}
    n_elec = len(mapping)

    network = load_pickle(NETWORK_PKL)
    G = nn2nx(network)
    deg_cent = nx.degree_centrality(G)

    all_results = {}

    for task_name, task_cfg in TASKS.items():
        print(f"\n--- {task_name} ---")
        raw = load_npy(task_cfg['features'])
        inp = load_npy(task_cfg['inputs']).ravel()
        tgt = load_npy(task_cfg['targets']).ravel()

        shift = task_cfg['target_shift']
        if shift > 0:
            raw, inp, tgt = raw[:-shift], inp[:-shift], tgt[shift:]

        split = int(len(raw) * TRAIN_SPLIT)
        raw_tr = raw[:split]
        inp_tr = inp[:split]
        tgt_tr = tgt[:split]

        # Original selection (from saved metrics)
        orig_df = pd.read_csv(OUTPUT_DIR / f'metrics_{task_name}.csv')
        orig_df['Score'] = score_electrodes(orig_df)
        orig_top = set(orig_df.nlargest(TOP_K, 'Score')['electrode_idx'].tolist())

        task_results = []

        for noise_level in STABILITY_NOISE_LEVELS:
            jaccards = []
            for trial in range(STABILITY_TRIALS):
                rng = np.random.RandomState(RANDOM_SEED + trial)
                raw_noisy = raw_tr + rng.normal(0, noise_level * np.std(raw_tr, axis=0), raw_tr.shape)

                rows = []
                for i in range(n_elec):
                    sig = raw_noisy[:, i]
                    node_id = int(idx_to_node[i])
                    rows.append({
                        'electrode_idx': i,
                        'node_id': node_id,
                        'MI_in': _mi(inp_tr, sig),
                        'MI_out': _mi(sig, tgt_tr),
                        'Temporal_MI': _max_lag_mi(sig, sig, LAG_SET),
                        'Lagged_MI': _max_lag_mi(sig, tgt_tr, LAG_SET),
                        'Topo_degree': deg_cent.get(node_id, 0.0),
                        'Redundancy': 0.0,  # skip full pairwise for speed
                    })

                df_noisy = pd.DataFrame(rows)
                df_noisy['Score'] = score_electrodes(df_noisy)
                noisy_top = set(df_noisy.nlargest(TOP_K, 'Score')['electrode_idx'].tolist())
                jaccards.append(_jaccard(orig_top, noisy_top))

            mean_j = np.mean(jaccards)
            std_j  = np.std(jaccards)
            task_results.append({
                'noise_level': noise_level,
                'jaccard_mean': mean_j,
                'jaccard_std': std_j,
            })
            print(f"  noise={noise_level}: Jaccard={mean_j:.3f} ± {std_j:.3f}")

        all_results[task_name] = task_results

    out = OUTPUT_DIR / 'selection_stability.json'
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Stability results -> {out}")


# ── 5b: Topology Analysis ───────────────────────────────────────
def topology_analysis():
    print("\n" + "=" * 60)
    print("STEP 5b -- Topology Analysis (Betweenness Centrality)")
    print("=" * 60)

    mapping = load_json(ELECTRODE_MAP_JSON)
    idx_to_node = {v: int(k) for k, v in mapping.items()}

    network = load_pickle(NETWORK_PKL)
    G = nn2nx(network)
    bet_cent = nx.betweenness_centrality(G, k=min(200, len(G)))
    deg_cent = nx.degree_centrality(G)

    with open(OUTPUT_DIR / 'electrode_selections.json') as f:
        selections = json.load(f)

    all_topo = {}

    for task_name in TASKS:
        print(f"\n--- {task_name} ---")
        sel = selections[task_name]

        # Betweenness for each subset
        topo_data = {}
        for sname in ['it_top5', 'degree_top5']:
            indices = sel[sname]['indices']
            nodes = [idx_to_node[i] for i in indices]
            bets = [bet_cent.get(n, 0.0) for n in nodes]
            degs = [deg_cent.get(n, 0.0) for n in nodes]
            topo_data[sname] = {
                'node_ids': nodes,
                'betweenness': bets,
                'degree': degs,
                'mean_betweenness': float(np.mean(bets)),
                'mean_degree': float(np.mean(degs)),
            }
            print(f"  {sname}: mean_bet={np.mean(bets):.5f}  mean_deg={np.mean(degs):.4f}")

        # All electrodes
        all_nodes = [idx_to_node[i] for i in range(len(mapping))]
        all_bets = [bet_cent.get(n, 0.0) for n in all_nodes]
        all_degs = [deg_cent.get(n, 0.0) for n in all_nodes]
        topo_data['all_electrodes'] = {
            'mean_betweenness': float(np.mean(all_bets)),
            'mean_degree': float(np.mean(all_degs)),
        }
        print(f"  all electrodes: mean_bet={np.mean(all_bets):.5f}  mean_deg={np.mean(all_degs):.4f}")

        # Full network
        all_graph_bets = list(bet_cent.values())
        topo_data['full_network'] = {
            'mean_betweenness': float(np.mean(all_graph_bets)),
            'median_betweenness': float(np.median(all_graph_bets)),
        }

        all_topo[task_name] = topo_data

    out = OUTPUT_DIR / 'topology_analysis.json'
    with open(out, 'w') as f:
        json.dump(all_topo, f, indent=2)
    print(f"\n[OK] Topology results -> {out}")


if __name__ == "__main__":
    test_selection_stability()
    topology_analysis()
