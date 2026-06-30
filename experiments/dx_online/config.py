"""
Configuration for Delayed XOR Online Learning Pipeline
"""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / 'outputs' / 'dx_online'
CACHE_DIR = BASE_DIR / 'outputs'

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Task Parameters
DELAYS = [5, 10]  # Test both delays
TOTAL_LENGTH = 3000
TRAIN_SPLIT = 0.667  # 2000 train, 1000 test
RANDOM_SEED = 42

# Voltage Mapping (Binary)
VOLTAGE_MAP = {
    0: 0.0,  # 0 → 0V
    1: 1.0,  # 1 → 1V
}

# Electrode Configuration
NUM_ELECTRODES = 16

# Grid Search Weight Configurations
# Weights for: [MI_out, AIS, TE, Red]
GRID_SCORES = [
    [1, 1, 1, 1],  # Equal (default)
    [2, 1, 1, 1],  # MI_out bias
    [1, 2, 1, 1],  # AIS bias (memory)
    [1, 1, 2, 1],  # TE bias (temporal influence)
    [1, 1, 1, 2],  # Red penalty
    [0, 1, 1, 1],  # No MI_out
    [1, 0, 1, 1],  # No AIS
]

# Robustness Test Parameters
NOISE_LEVELS = [0.0, 0.01, 0.05, 0.10]
DROPOUT_RATES = [0.0, 0.1, 0.2, 0.3]
RANDOM_TRIALS = 10  # For random subset

# RLS Parameters
RLS_LAMBDA = 1.0  # Forgetting factor
RLS_EPSILON = 1000.0  # Initial P matrix scaling
CONVERGENCE_THRESHOLD = 0.90  # 90% accuracy

# Polynomial Features
POLY_DEGREE = 2  # For polynomial RLS

# Visualization
PLOT_DPI = 150
PLOT_FIGSIZE = (10, 6)
