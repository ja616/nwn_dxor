"""
Pipeline V2 -- Step 4: Robustness Testing
==========================================
Noise injection  -- Gaussian noise scaled by feature σ
Dropout          -- ENTIRE electrodes zeroed (all features), not individual columns

Both applied to train AND test to simulate realistic hardware degradation.
Results averaged over ROBUSTNESS_TRIALS seeds.
"""
import sys, json
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pipeline_v2.config import (
    TASKS, OUTPUT_DIR, RLS_LAMBDA, TRAIN_SPLIT,
    NOISE_LEVELS, DROPOUT_RATES, ROBUSTNESS_TRIALS, RANDOM_SEED
)
from pipeline_v2.models import OnlineRLS, OnlineRLS_Regression
from core.io_utils import load_npy, ensure_dir


def _load_and_split(task_name):
    cfg = TASKS[task_name]
    X = load_npy(cfg['features'])
    y = load_npy(cfg['targets']).ravel()
    shift = cfg['target_shift']
    if shift > 0:
        X, y = X[:-shift], y[shift:]
    n = int(len(X) * TRAIN_SPLIT)
    X_tr, X_te = X[:n], X[n:]
    y_tr, y_te = y[:n], y[n:]
    # Standardize targets for regression
    if cfg['type'] == 'regression':
        y_mean = float(np.mean(y_tr))
        y_std  = float(np.std(y_tr)) if np.std(y_tr) > 0 else 1.0
        y_tr = (y_tr - y_mean) / y_std
        y_te = (y_te - y_mean) / y_std
    return X_tr, y_tr, X_te, y_te


def _prepare_labels(y_tr, y_te, task_type):
    """For classification: remap + one-hot. For regression: passthrough."""
    if task_type == 'classification':
        unique = np.unique(np.concatenate([y_tr, y_te]))
        lmap = {old: new for new, old in enumerate(unique)}
        y_tr_m = np.array([lmap[l] for l in y_tr])
        y_te_m = np.array([lmap[l] for l in y_te])
        n_c = len(unique)
        y_tr_oh = np.eye(n_c)[y_tr_m.astype(int)]
        return y_tr_m, y_te_m, y_tr_oh, n_c
    return y_tr, y_te, None, None


def _train_and_eval(Xtr, y_tr, Xte, y_te, task_type, y_tr_oh=None, n_classes=None):
    """Train online RLS and return performance."""
    if task_type == 'classification':
        rls = OnlineRLS(Xtr.shape[1], n_classes, lambda_init=RLS_LAMBDA)
        for x, yoh in zip(Xtr, y_tr_oh):
            rls.update(x, yoh)
        return rls.evaluate(Xte, y_te)
    else:
        # Add bias column for regression
        Xtr_b = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        Xte_b = np.hstack([Xte, np.ones((len(Xte), 1))])
        rls = OnlineRLS_Regression(Xtr_b.shape[1], lambda_init=RLS_LAMBDA)
        for x, yv in zip(Xtr_b, y_tr):
            rls.update(x, yv)
        return rls.evaluate(Xte_b, y_te)


# ── NOISE ────────────────────────────────────────────────────────
def test_noise():
    print("=" * 60)
    print("STEP 4a -- Noise Robustness")
    print("=" * 60)

    with open(OUTPUT_DIR / 'electrode_selections.json') as f:
        selections = json.load(f)

    all_results = {}

    for task_name, task_cfg in TASKS.items():
        print(f"\n--- {task_name} ---")
        X_tr_raw, y_tr, X_te_raw, y_te = _load_and_split(task_name)
        scaler = StandardScaler().fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw)
        X_te = scaler.transform(X_te_raw)
        feature_std = np.std(X_tr, axis=0)

        sel = selections[task_name]
        task_type = task_cfg['type']
        y_tr_m, y_te_m, y_tr_oh, n_c = _prepare_labels(y_tr, y_te, task_type)

        subset_keys = ['full16', 'it_top5', 'degree_top5']
        task_results = []

        for noise in NOISE_LEVELS:
            print(f"  noise={noise}")
            for sname in subset_keys:
                indices = sel[sname]['indices']
                perfs = []
                for trial in range(ROBUSTNESS_TRIALS):
                    rng = np.random.RandomState(RANDOM_SEED + trial)
                    Xtr_n = X_tr.copy()
                    Xte_n = X_te.copy()
                    if noise > 0:
                        Xtr_n += rng.normal(0, noise * feature_std, Xtr_n.shape)
                        Xte_n += rng.normal(0, noise * feature_std, Xte_n.shape)
                    p = _train_and_eval(
                        Xtr_n[:, indices], y_tr_m, Xte_n[:, indices], y_te_m,
                        task_type, y_tr_oh, n_c
                    )
                    perfs.append(p)

                task_results.append({
                    'subset': sname, 'noise': noise,
                    'mean': float(np.mean(perfs)), 'std': float(np.std(perfs)),
                })
                print(f"    {sname:15s}: {np.mean(perfs):.4f} ± {np.std(perfs):.4f}")

            # Random-5
            random_perfs_all = []
            for subset in sel['random5']['subsets']:
                for trial in range(ROBUSTNESS_TRIALS):
                    rng = np.random.RandomState(RANDOM_SEED + 100 + trial)
                    Xtr_n = X_tr.copy()
                    Xte_n = X_te.copy()
                    if noise > 0:
                        Xtr_n += rng.normal(0, noise * feature_std, Xtr_n.shape)
                        Xte_n += rng.normal(0, noise * feature_std, Xte_n.shape)
                    p = _train_and_eval(
                        Xtr_n[:, subset], y_tr_m, Xte_n[:, subset], y_te_m,
                        task_type, y_tr_oh, n_c
                    )
                    random_perfs_all.append(p)

            task_results.append({
                'subset': 'random5', 'noise': noise,
                'mean': float(np.mean(random_perfs_all)),
                'std': float(np.std(random_perfs_all)),
            })
            print(f"    {'random5':15s}: {np.mean(random_perfs_all):.4f} ± {np.std(random_perfs_all):.4f}")

        all_results[task_name] = task_results

    out = OUTPUT_DIR / 'robustness_noise.json'
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Noise results -> {out}")
    return all_results


# ── DROPOUT ──────────────────────────────────────────────────────
def test_dropout():
    print("\n" + "=" * 60)
    print("STEP 4b -- Dropout Robustness (ENTIRE electrodes)")
    print("=" * 60)

    with open(OUTPUT_DIR / 'electrode_selections.json') as f:
        selections = json.load(f)

    all_results = {}

    for task_name, task_cfg in TASKS.items():
        print(f"\n--- {task_name} ---")
        X_tr_raw, y_tr, X_te_raw, y_te = _load_and_split(task_name)
        scaler = StandardScaler().fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw)
        X_te = scaler.transform(X_te_raw)

        sel = selections[task_name]
        task_type = task_cfg['type']
        y_tr_m, y_te_m, y_tr_oh, n_c = _prepare_labels(y_tr, y_te, task_type)

        subset_keys = ['full16', 'it_top5', 'degree_top5']
        task_results = []

        for rate in DROPOUT_RATES:
            print(f"  dropout={rate}")
            for sname in subset_keys:
                indices = sel[sname]['indices']
                perfs = []
                for trial in range(ROBUSTNESS_TRIALS):
                    rng = np.random.RandomState(RANDOM_SEED + trial)
                    Xtr_d = X_tr.copy()
                    Xte_d = X_te.copy()
                    if rate > 0:
                        # Drop ENTIRE electrodes (zero all their time-steps)
                        drop_mask = rng.rand(X_tr.shape[1]) < rate
                        Xtr_d[:, drop_mask] = 0.0
                        Xte_d[:, drop_mask] = 0.0

                    p = _train_and_eval(
                        Xtr_d[:, indices], y_tr_m, Xte_d[:, indices], y_te_m,
                        task_type, y_tr_oh, n_c
                    )
                    perfs.append(p)

                task_results.append({
                    'subset': sname, 'dropout': rate,
                    'mean': float(np.mean(perfs)), 'std': float(np.std(perfs)),
                })
                print(f"    {sname:15s}: {np.mean(perfs):.4f} ± {np.std(perfs):.4f}")

            # Random-5
            random_perfs_all = []
            for subset in sel['random5']['subsets']:
                for trial in range(ROBUSTNESS_TRIALS):
                    rng = np.random.RandomState(RANDOM_SEED + 100 + trial)
                    Xtr_d = X_tr.copy()
                    Xte_d = X_te.copy()
                    if rate > 0:
                        drop_mask = rng.rand(X_tr.shape[1]) < rate
                        Xtr_d[:, drop_mask] = 0.0
                        Xte_d[:, drop_mask] = 0.0
                    p = _train_and_eval(
                        Xtr_d[:, subset], y_tr_m, Xte_d[:, subset], y_te_m,
                        task_type, y_tr_oh, n_c
                    )
                    random_perfs_all.append(p)

            task_results.append({
                'subset': 'random5', 'dropout': rate,
                'mean': float(np.mean(random_perfs_all)),
                'std': float(np.std(random_perfs_all)),
            })
            print(f"    {'random5':15s}: {np.mean(random_perfs_all):.4f} ± {np.std(random_perfs_all):.4f}")

        all_results[task_name] = task_results

    out = OUTPUT_DIR / 'robustness_dropout.json'
    with open(out, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Dropout results -> {out}")
    return all_results


if __name__ == "__main__":
    test_noise()
    test_dropout()
