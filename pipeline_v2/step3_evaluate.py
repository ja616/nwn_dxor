"""
Pipeline V2 -- Step 3: Evaluate Performance
============================================
Train each subset with Online RLS (classification or regression)
and record test-set performance.

Subsets evaluated per task:
  - full16        (upper bound)
  - it_top5       (our method)
  - degree_top5   (baseline)
  - random5       (mean ± std over RANDOM_TRIALS seeds)
"""
import sys, json
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pipeline_v2.config import (
    TASKS, OUTPUT_DIR, RLS_LAMBDA, TRAIN_SPLIT, RANDOM_SEED, RANDOM_TRIALS,
    EXPANSION_DELAY, EXPANSION_SQUARES
)
from pipeline_v2.models import OnlineRLS, OnlineRLS_Regression, IncrementalKernelRidge
from core.io_utils import load_npy, ensure_dir


def _load_and_split(task_name):
    """Load features/targets, apply shift, split, scale. Add bias for regression."""
    cfg = TASKS[task_name]
    X = load_npy(cfg['features'])
    y = load_npy(cfg['targets']).ravel()

    shift = cfg['target_shift']
    if shift > 0:
        X, y = X[:-shift], y[shift:]

    n = int(len(X) * TRAIN_SPLIT)
    X_tr, X_te = X[:n], X[n:]
    y_tr, y_te = y[:n], y[n:]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    # For regression: standardize targets and add bias column
    is_regression = cfg['type'] == 'regression'
    y_mean, y_std = 0.0, 1.0
    if is_regression:
        y_mean = float(np.mean(y_tr))
        y_std  = float(np.std(y_tr)) if np.std(y_tr) > 0 else 1.0
        y_tr = (y_tr - y_mean) / y_std
        y_te = (y_te - y_mean) / y_std
        # Add bias column
        X_tr = np.hstack([X_tr, np.ones((len(X_tr), 1))])
        X_te = np.hstack([X_te, np.ones((len(X_te), 1))])

    return X_tr, y_tr, X_te, y_te


def _train_classification(X_tr, y_tr, X_te, y_te, indices):
    """Train OnlineRLS classifier on given electrode indices."""
    Xtr, Xte = X_tr[:, indices], X_te[:, indices]

    unique = np.unique(np.concatenate([y_tr, y_te]))
    label_map = {old: new for new, old in enumerate(unique)}
    y_tr_m = np.array([label_map[l] for l in y_tr])
    y_te_m = np.array([label_map[l] for l in y_te])
    n_classes = len(unique)
    y_tr_oh = np.eye(n_classes)[y_tr_m.astype(int)]

    rls = OnlineRLS(Xtr.shape[1], n_classes, lambda_init=RLS_LAMBDA)
    for x, y_oh in zip(Xtr, y_tr_oh):
        rls.update(x, y_oh)

    return rls.evaluate(Xte, y_te_m)


def _train_regression(X_tr, y_tr, X_te, y_te, indices):
    """Train OnlineRLS_Regression on given electrode indices.
    Bias column (last col) is always included for regression."""
    bias_idx = X_tr.shape[1] - 1  # last column is bias
    full_indices = list(indices) + [bias_idx]
    Xtr, Xte = X_tr[:, full_indices], X_te[:, full_indices]

    rls = OnlineRLS_Regression(Xtr.shape[1], lambda_init=RLS_LAMBDA)
    for x, y_val in zip(Xtr, y_tr):
        rls.update(x, y_val)

    return rls.evaluate(Xte, y_te)


def _train_fn(task_name):
    return _train_classification if TASKS[task_name]['type'] == 'classification' else _train_regression


def _expand_features(X, y, depth=EXPANSION_DELAY, include_squares=EXPANSION_SQUARES):
    """
    Constructs temporal delay embeddings.
    Only works on the subset of electrodes already selected.
    X: (samples, n_selected)
    """
    if depth == 0:
        return X, y
    
    n_samples, n_features = X.shape
    new_samples = n_samples - depth
    
    # Linear delays: [x(t), x(t-1), ..., x(t-depth)]
    # Note: X[depth:] is x(t), X[depth-1:-1] is x(t-1), etc.
    expanded = []
    for d in range(depth + 1):
        expanded.append(X[depth-d : n_samples-d])
    
    linear = np.hstack(expanded)
    
    if include_squares:
        squares = linear ** 2
        final_X = np.hstack([linear, squares])
    else:
        final_X = linear
        
    # Align target: only the samples from 'depth' onwards are valid
    final_y = y[depth:]
    
    return final_X, final_y


def _train_expanded(X_tr, y_tr, X_te, y_te, indices, task_type):
    """
    Performs expansion on selected indices, then trains Online RLS.
    """
    # 1. Slice selected electrodes (original features, BEFORE bias)
    # Note: _load_and_split adds bias for regression, so we take X_tr[:, :-1]
    is_reg = (task_type == 'regression')
    Xtr_sub = X_tr[:, indices]
    Xte_sub = X_te[:, indices]
    
    # 2. Expand
    Xtr_exp, ytr_exp = _expand_features(Xtr_sub, y_tr)
    Xte_exp, yte_exp = _expand_features(Xte_sub, y_te)
    
    # 3. Add bias back for regression (if Linear RLS)
    # Note: Kernel RLS handles bias internally/via kernel, but we'll leave it out for Kernel
    # Actually, we should allow passing 'model_type' to this function.
    pass  # We will refactor this entirely to handle kernel modes below.


def _train_kernel_regression(X_tr, y_tr, X_te, y_te, indices):
    """Train IncrementalKernelRidge on given electrode indices."""
    Xtr, Xte = X_tr[:, indices], X_te[:, indices]
    krls = IncrementalKernelRidge(kernel_type='rbf', lambda_reg=0.1, batch_size=100)
    for x, y_val in zip(Xtr, y_tr):
        krls.update(x, y_val)
    return krls.evaluate(Xte, y_te)


def _train_expanded_mode(X_tr, y_tr, X_te, y_te, indices, task_type, use_kernel=False):
    is_reg = (task_type == 'regression')
    Xtr_sub = X_tr[:, indices]
    Xte_sub = X_te[:, indices]
    
    Xtr_exp, ytr_exp = _expand_features(Xtr_sub, y_tr)
    Xte_exp, yte_exp = _expand_features(Xte_sub, y_te)
    
    if use_kernel:
        krls = IncrementalKernelRidge(kernel_type='rbf', lambda_reg=0.1, batch_size=100)
        for x, y_val in zip(Xtr_exp, ytr_exp):
            krls.update(x, y_val)
        return krls.evaluate(Xte_exp, yte_exp)
    
    if is_reg:
        Xtr_exp = np.hstack([Xtr_exp, np.ones((len(Xtr_exp), 1))])
        Xte_exp = np.hstack([Xte_exp, np.ones((len(Xte_exp), 1))])
        rls = OnlineRLS_Regression(Xtr_exp.shape[1], lambda_init=RLS_LAMBDA)
        for x, y_val in zip(Xtr_exp, ytr_exp):
            rls.update(x, y_val)
        return rls.evaluate(Xte_exp, yte_exp)
    else:
        unique = np.unique(np.concatenate([ytr_exp, yte_exp]))
        lmap = {old: new for new, old in enumerate(unique)}
        y_tr_m = np.array([lmap[l] for l in ytr_exp])
        y_te_m = np.array([lmap[l] for l in yte_exp])
        n_classes = len(unique)
        y_tr_oh = np.eye(n_classes)[y_tr_m.astype(int)]
        rls = OnlineRLS(Xtr_exp.shape[1], n_classes, lambda_init=RLS_LAMBDA)
        for x, y_oh in zip(Xtr_exp, y_tr_oh):
            rls.update(x, y_oh)
        return rls.evaluate(Xte_exp, y_te_m)


# ── main ─────────────────────────────────────────────────────────
def evaluate_performance():
    print("=" * 60)
    print("STEP 3 -- Evaluate Performance (Online RLS)")
    print("=" * 60)

    with open(OUTPUT_DIR / 'electrode_selections.json') as f:
        selections = json.load(f)

    all_results = {}

    for task_name in TASKS:
        print(f"\n--- {task_name} ---")
        sel = selections[task_name]
        X_tr, y_tr, X_te, y_te = _load_and_split(task_name)
        train = _train_fn(task_name)
        task_type = TASKS[task_name]['type']
        metric_name = 'accuracy' if task_type == 'classification' else 'R2'

        results = {}

        # Determine modes
        if task_name == 'narma10':
            modes = ['linear', 'kernel', 'expanded_linear', 'expanded_kernel']
        else:
            modes = ['standard']
            
        for mode in modes:
            results[mode] = {}
            print(f"  [{mode.upper()} READOUT]")
            
            def _run_train(idxs):
                if mode == 'standard' or mode == 'linear':
                    return train(X_tr, y_tr, X_te, y_te, idxs)
                elif mode == 'kernel':
                    # No bias needed for kernel
                    Xtr_nobias = X_tr[:, :-1] if task_type == 'regression' else X_tr
                    Xte_nobias = X_te[:, :-1] if task_type == 'regression' else X_te
                    return _train_kernel_regression(Xtr_nobias, y_tr, Xte_nobias, y_te, idxs)
                elif mode == 'expanded_linear':
                    Xtr_nobias = X_tr[:, :-1] if task_type == 'regression' else X_tr
                    Xte_nobias = X_te[:, :-1] if task_type == 'regression' else X_te
                    return _train_expanded_mode(Xtr_nobias, y_tr, Xte_nobias, y_te, idxs, task_type, use_kernel=False)
                elif mode == 'expanded_kernel':
                    Xtr_nobias = X_tr[:, :-1] if task_type == 'regression' else X_tr
                    Xte_nobias = X_te[:, :-1] if task_type == 'regression' else X_te
                    return _train_expanded_mode(Xtr_nobias, y_tr, Xte_nobias, y_te, idxs, task_type, use_kernel=True)

            # Full-16
            perf = _run_train(sel['full16']['indices'])
            results[mode]['full16'] = {'performance': perf}
            print(f"    full16       : {metric_name}={perf:.4f}")

            # IT-Top-5
            perf = _run_train(sel['it_top5']['indices'])
            results[mode]['it_top5'] = {'performance': perf, 'indices': sel['it_top5']['indices']}
            print(f"    it_top5      : {metric_name}={perf:.4f}")

            # Degree-Top-5
            perf = _run_train(sel['degree_top5']['indices'])
            results[mode]['degree_top5'] = {'performance': perf, 'indices': sel['degree_top5']['indices']}
            print(f"    degree_top5  : {metric_name}={perf:.4f}")

            # Random-5 (mean ± std)
            random_perfs = []
            for trial_idx, subset in enumerate(sel['random5']['subsets']):
                p = _run_train(subset)
                random_perfs.append(p)
            mean_r = np.mean(random_perfs)
            std_r  = np.std(random_perfs)
            results[mode]['random5'] = {
                'performance_mean': mean_r,
                'performance_std': std_r,
                'all_trials': random_perfs,
            }
            print(f"    random5      : {metric_name}={mean_r:.4f} ± {std_r:.4f}")

        all_results[task_name] = results

    out = OUTPUT_DIR / 'performance_results.json'
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else o)

    print(f"\n[OK] Step 3 complete -> {out}")
    return all_results


if __name__ == "__main__":
    evaluate_performance()
