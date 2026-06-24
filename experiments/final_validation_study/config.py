import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / 'outputs' / 'final_validation'

SEEDS = [42, 101, 202]
DELAYS = [5, 10, 20]

# Network definitions: (wires_count, Lx, Ly, centroid_dispersion, recorded_electrodes)
NETWORKS = {
    'Standard': (1500, 500, 500, 200, 16),
    'Large':    (6000, 1000, 1000, 400, 64)
}

TOTAL_LENGTH = 20000  # 20,000 timesteps for high stability
TRAIN_SPLIT = 0.8

# Pipeline V2 Validated Weights
SCORING_WEIGHTS = [0.20, 0.25, 0.20, 0.20, 0.10, 0.05]
LAG_SET = (1, 5, 10, 20) # Expanded to capture tau=20

VOLTAGE_MAP = {0: 0.0, 1: 1.0}
