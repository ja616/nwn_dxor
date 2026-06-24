"""
Pipeline V2 -- Step 1: Compute Information-Theoretic Metrics
============================================================
Computes per-electrode metrics using ONLY the training split.

Metrics (correctly named):
  MI_in           -- Mutual Information with input signal
  MI_out          -- Mutual Information with target (train-only)
  Temporal_MI     -- max-lag MI of electrode signal with itself  (memory proxy)
  Lagged_MI       -- max-lag MI of electrode signal with target  (influence proxy)
  Topo            -- degree centrality from network graph
  Redundancy      -- mean pairwise MI with other electrodes

NO use of "Transfer Entropy" or "Active Information Storage".
"""
import sys, json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from sklearn.feature_selection import mutual_info_regression

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pipeline_v2.config import (
    TASKS, NETWORK_PKL, ELECTRODE_MAP_JSON, OUTPUT_DIR,
    TRAIN_SPLIT, LAG_SET, NUM_ELECTRODES
)
from core.io_utils import load_npy, load_pickle, load_json, ensure_dir
from core.network import nn2nx


# ── helpers ──────────────────────────────────────────────────────
def _mi(x, y):
    """MI between two 1-D arrays."""
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return float(mutual_info_regression(x, y, discrete_features=False, random_state=42)[0])


def _max_lag_mi(x, y, lags):
    """max over lags of MI(x[:-lag], y[lag:])."""
    best = 0.0
    for lag in lags:
        if lag >= len(x):
            continue
        val = _mi(x[:-lag], y[lag:])
        if val > best:
            best = val
    return best


def _self_max_lag_mi(x, lags):
    """max over lags of MI(x[:-lag], x[lag:])  -- temporal memory proxy."""
    return _max_lag_mi(x, x, lags)


# ── main ─────────────────────────────────────────────────────────
def compute_metrics():
    print("=" * 60)
    print("STEP 1 -- Compute IT Metrics (leak-free)")
    print("=" * 60)

    # Load electrode mapping
    mapping = load_json(ELECTRODE_MAP_JSON)          # {"node_id": col_index}
    idx_to_node = {v: k for k, v in mapping.items()}

    # Load network graph for topology
    network = load_pickle(NETWORK_PKL)
    G = nn2nx(network)
    deg_cent = nx.degree_centrality(G)
    bet_cent = nx.betweenness_centrality(G, k=min(100, len(G)))

    for task_name, task_cfg in TASKS.items():
        print(f"\n--- {task_name} ---")

        raw   = load_npy(task_cfg['features'])       # (T, 16)
        inp   = load_npy(task_cfg['inputs'])          # (T,) or (T,1)
        tgt   = load_npy(task_cfg['targets'])         # (T,)

        # Apply target shift if needed
        shift = task_cfg['target_shift']
        if shift > 0:
            raw = raw[:-shift]
            inp = inp[:-shift] if inp.ndim == 1 else inp[:-shift]
            tgt = tgt[shift:]

        # ── TRAIN SPLIT ONLY ─────────────────────────────────────
        split = int(len(raw) * TRAIN_SPLIT)
        raw_tr = raw[:split]
        inp_tr = inp[:split].ravel()
        tgt_tr = tgt[:split].ravel()

        print(f"  Samples: {len(raw)} total, {split} train")

        rows = []
        # Pre-compute redundancy (pairwise MI on train)
        print("  Computing redundancy …")
        red_map = {}
        for i in range(NUM_ELECTRODES):
            mis = []
            for j in range(NUM_ELECTRODES):
                if i == j:
                    continue
                mis.append(_mi(raw_tr[:, i], raw_tr[:, j]))
            red_map[i] = float(np.mean(mis))

        print("  Computing per-electrode metrics …")
        for i in range(NUM_ELECTRODES):
            sig = raw_tr[:, i]
            node_id = int(idx_to_node[i])

            mi_in      = _mi(inp_tr, sig)
            mi_out     = _mi(sig, tgt_tr)                        # train only
            temporal   = _self_max_lag_mi(sig, LAG_SET)           # memory proxy
            lagged     = _max_lag_mi(sig, tgt_tr, LAG_SET)       # influence proxy
            topo_deg   = deg_cent.get(node_id, 0.0)
            topo_bet   = bet_cent.get(node_id, 0.0)
            red        = red_map[i]

            rows.append({
                'electrode_idx': i,
                'node_id': node_id,
                'MI_in': mi_in,
                'MI_out': mi_out,
                'Temporal_MI': temporal,
                'Lagged_MI': lagged,
                'Topo_degree': topo_deg,
                'Topo_betweenness': topo_bet,
                'Redundancy': red,
            })

            print(f"    [{i:2d}] node {node_id:5d}  "
                  f"MI_in={mi_in:.3f}  MI_out={mi_out:.3f}  "
                  f"Temp={temporal:.3f}  Lag={lagged:.3f}  "
                  f"Deg={topo_deg:.4f}  Bet={topo_bet:.4f}  Red={red:.3f}")

        df = pd.DataFrame(rows)
        out_path = OUTPUT_DIR / f'metrics_{task_name}.csv'
        ensure_dir(out_path.parent)
        df.to_csv(out_path, index=False)
        print(f"  Saved -> {out_path}")

    print("\n[OK] Step 1 complete.")


if __name__ == "__main__":
    compute_metrics()
