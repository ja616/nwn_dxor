import sys
import numpy as np
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from pipeline_v2.step3_evaluate import _load_and_split
from pipeline_v2.models import OnlineRLS_Regression
from pipeline_v2.config import RLS_LAMBDA

def compute_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred)**2)
    var_y = np.var(y_true)
    nmse = mse / var_y if var_y > 0 else float('inf')
    nrmse = np.sqrt(nmse)
    mae = np.mean(np.abs(y_true - y_pred))
    return nmse, nrmse, mae

def eval_temporal_metrics(task_name, indices):
    X_tr, y_tr, X_te, y_te = _load_and_split(task_name)
    
    bias_idx = X_tr.shape[1] - 1
    full_indices = list(indices) + [bias_idx]
    Xtr, Xte = X_tr[:, full_indices], X_te[:, full_indices]
    
    rls = OnlineRLS_Regression(Xtr.shape[1], lambda_init=RLS_LAMBDA)
    for x, y_val in zip(Xtr, y_tr):
        rls.update(x, y_val)
        
    y_pred = rls.predict(Xte)
    
    return compute_metrics(y_te, y_pred)

if __name__ == '__main__':
    narma_indices = [1, 3, 6, 11, 4]
    nmse, nrmse, mae = eval_temporal_metrics('narma10', narma_indices)
    print(f"NARMA10 (Linear) IT Top-5: NMSE={nmse:.4f}, NRMSE={nrmse:.4f}, MAE={mae:.4f}")
    
    mg_indices = [1, 10, 3, 11, 6]
    nmse, nrmse, mae = eval_temporal_metrics('mackey_glass', mg_indices)
    print(f"Mackey-Glass (Standard) IT Top-5: NMSE={nmse:.4f}, NRMSE={nrmse:.4f}, MAE={mae:.4f}")
