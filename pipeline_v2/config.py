"""
Pipeline V2 -- Central Configuration
All paths, parameters, and constants in one place.
No task-specific hardcoding. No Delayed XOR.
"""
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parents[1]
DATA_DIR    = REPO_ROOT / 'outputs'                  # pre-existing signals
PIPELINE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR   = PIPELINE_DIR / 'results'

# ─── Tasks (ONLY these three) ───────────────────────────────────
TASKS = {
    'mnist': {
        'type': 'classification',
        'features': DATA_DIR / 'raw_mnist.npy',
        'targets':  DATA_DIR / 'targets_mnist.npy',
        'inputs':   DATA_DIR / 'inputs_mnist.npy',
        'target_shift': 0,
    },
    'narma10': {
        'type': 'regression',
        'features': DATA_DIR / 'raw_narma10.npy',
        'targets':  DATA_DIR / 'targets_narma10.npy',
        'inputs':   DATA_DIR / 'inputs_narma10.npy',
        'target_shift': 10,
    },
    'mackey_glass': {
        'type': 'regression',
        'features': DATA_DIR / 'raw_mackey_glass.npy',
        'targets':  DATA_DIR / 'targets_mackey_glass.npy',
        'inputs':   DATA_DIR / 'inputs_mackey_glass.npy',
        'target_shift': 1,
    },
}

# ─── Network ─────────────────────────────────────────────────────
NETWORK_PKL       = DATA_DIR / 'network.pkl'
ELECTRODE_MAP_JSON = DATA_DIR / 'electrode_mapping.json'
NUM_ELECTRODES     = 16

# ─── Train / Test ────────────────────────────────────────────────
TRAIN_SPLIT  = 0.8
RANDOM_SEED  = 42

# ─── IT Metrics ──────────────────────────────────────────────────
# Data-driven lag sweep (NO task-specific hardcoding)
LAG_SET = (1, 5, 10)

# ─── Scoring weights  ───────────────────────────────────────────
# Score(i) = w0·MI_in + w1·MI_out + w2·Temporal_MI + w3·Lagged_MI
#          + w4·Topo  - w5·Redundancy
# These are the ONLY weights used everywhere.
SCORING_WEIGHTS = [0.20, 0.25, 0.20, 0.20, 0.10, 0.05]

# ─── Subset sizes ───────────────────────────────────────────────
TOP_K        = 5
RANDOM_TRIALS = 10      # seeds for random baseline

# ─── RLS Parameters ─────────────────────────────────────────────
RLS_LAMBDA   = 1000     # initial P matrix scaling

# ─── Temporal Feature Expansion (Readout Upgrade) ───────────────
EXPANSION_DELAY   = 10     # x(t) to x(t-10) -> 11 features per electrode
EXPANSION_SQUARES = True   # include quadratic terms

# ─── Robustness ──────────────────────────────────────────────────
NOISE_LEVELS   = [0.0, 0.01, 0.05, 0.10]
DROPOUT_RATES  = [0.0, 0.1, 0.2, 0.3]
ROBUSTNESS_TRIALS = 10

# ─── Selection Stability ────────────────────────────────────────
STABILITY_NOISE_LEVELS = [0.01, 0.05, 0.10]
STABILITY_TRIALS       = 10

# ─── Plotting ────────────────────────────────────────────────────
PLOT_DPI     = 150
PLOT_FIGSIZE = (12, 5)
