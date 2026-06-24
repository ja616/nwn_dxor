"""
Pipeline V2 -- Step 2: Select Electrodes
=========================================
Single scoring formula used EVERYWHERE:

  Score(i) = w0·MI_in  + w1·MI_out  + w2·Temporal_MI
           + w3·Lagged_MI + w4·Topo  - w5·Redundancy

All metrics are min-max normalised to [0,1] before combining.

Outputs:
  - IT-Top-5          (our method)
  - Degree-Top-5      (baseline: highest degree centrality)
  - Random-5 × N      (baseline: averaged over RANDOM_TRIALS seeds)
  - Full-16           (upper bound)
"""
import sys, json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pipeline_v2.config import (
    TASKS, OUTPUT_DIR, SCORING_WEIGHTS, TOP_K,
    RANDOM_TRIALS, RANDOM_SEED, NUM_ELECTRODES
)
from core.io_utils import ensure_dir


# ── scoring function (THE ONLY ONE) ─────────────────────────────
def score_electrodes(df, weights=None):
    """
    Apply the unified scoring formula.
    Returns Series of scores indexed like df.
    """
    if weights is None:
        weights = SCORING_WEIGHTS

    cols = ['MI_in', 'MI_out', 'Temporal_MI', 'Lagged_MI', 'Topo_degree', 'Redundancy']

    # min-max normalise each column
    normed = pd.DataFrame(index=df.index)
    for c in cols:
        lo, hi = df[c].min(), df[c].max()
        normed[c] = (df[c] - lo) / (hi - lo) if hi > lo else 0.0

    scores = (
        weights[0] * normed['MI_in']
      + weights[1] * normed['MI_out']
      + weights[2] * normed['Temporal_MI']
      + weights[3] * normed['Lagged_MI']
      + weights[4] * normed['Topo_degree']
      - weights[5] * normed['Redundancy']
    )
    return scores


# ── main ─────────────────────────────────────────────────────────
def select_electrodes():
    print("=" * 60)
    print("STEP 2 -- Electrode Selection")
    print("=" * 60)

    all_selections = {}

    for task_name in TASKS:
        print(f"\n--- {task_name} ---")
        metrics_path = OUTPUT_DIR / f'metrics_{task_name}.csv'
        df = pd.read_csv(metrics_path)

        # IT-scored Top-K
        df['Score'] = score_electrodes(df)
        top_k = df.nlargest(TOP_K, 'Score')
        top_k_indices = top_k['electrode_idx'].tolist()
        top_k_nodes   = top_k['node_id'].tolist()

        # Degree centrality Top-K
        degree_k = df.nlargest(TOP_K, 'Topo_degree')
        degree_k_indices = degree_k['electrode_idx'].tolist()
        degree_k_nodes   = degree_k['node_id'].tolist()

        # Random Top-K (multiple seeds)
        random_subsets = []
        for trial in range(RANDOM_TRIALS):
            rng = np.random.RandomState(RANDOM_SEED + trial)
            idx = sorted(rng.choice(NUM_ELECTRODES, TOP_K, replace=False).tolist())
            random_subsets.append(idx)

        # Full-16
        full_indices = list(range(NUM_ELECTRODES))

        selections = {
            'full16': {
                'indices': full_indices,
                'description': 'All 16 electrodes (upper bound)',
            },
            'it_top5': {
                'indices': top_k_indices,
                'node_ids': top_k_nodes,
                'scores': top_k['Score'].tolist(),
                'description': f'Top-{TOP_K} by IT scoring',
            },
            'degree_top5': {
                'indices': degree_k_indices,
                'node_ids': degree_k_nodes,
                'description': f'Top-{TOP_K} by degree centrality (baseline)',
            },
            'random5': {
                'subsets': random_subsets,
                'description': f'Random-{TOP_K} averaged over {RANDOM_TRIALS} seeds',
            },
        }

        all_selections[task_name] = selections

        # Print summary
        print(f"  IT-Top-{TOP_K}     : indices {top_k_indices}  nodes {top_k_nodes}")
        print(f"  Degree-Top-{TOP_K} : indices {degree_k_indices}  nodes {degree_k_nodes}")
        print(f"  Random-{TOP_K}    : {RANDOM_TRIALS} subsets generated")

        # Save per-task ranked table
        ranked = df.sort_values('Score', ascending=False)
        ranked.to_csv(OUTPUT_DIR / f'ranked_{task_name}.csv', index=False)

    # Save all selections
    out = OUTPUT_DIR / 'electrode_selections.json'
    # Convert numpy ints
    def convert(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError
    with open(out, 'w') as f:
        json.dump(all_selections, f, indent=2, default=convert)

    print(f"\n[OK] Step 2 complete -- selections saved -> {out}")
    return all_selections


if __name__ == "__main__":
    select_electrodes()
