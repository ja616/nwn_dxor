import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from pipeline_v2.step3_evaluate import _load_and_split, _train_fn

def eval_mg():
    X_tr, y_tr, X_te, y_te = _load_and_split('mackey_glass')
    train = _train_fn('mackey_glass')
    
    indices_mi_in = [1, 0, 13, 10, 6]
    indices_mi_out = [10, 1, 0, 13, 3]
    
    perf_in = train(X_tr, y_tr, X_te, y_te, indices_mi_in)
    perf_out = train(X_tr, y_tr, X_te, y_te, indices_mi_out)
    
    print(f"Mackey-Glass (Only MI_in) R2: {perf_in}")
    print(f"Mackey-Glass (Only MI_out) R2: {perf_out}")

if __name__ == '__main__':
    eval_mg()
