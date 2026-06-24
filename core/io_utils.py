import pickle
import json
import os
import numpy as np
from pathlib import Path
from typing import Any, Dict

def save_pickle(obj: Any, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(path: str | Path) -> Any:
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_json(obj: Dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)

def load_json(path: str | Path) -> Dict:
    with open(path, 'r') as f:
        return json.load(f)

def save_npy(arr: np.ndarray, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)

def load_npy(path: str | Path) -> np.ndarray:
    return np.load(path)

def ensure_dir(path: str | Path):
    Path(path).mkdir(parents=True, exist_ok=True)
