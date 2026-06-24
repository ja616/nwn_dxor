import pandas as pd
from pathlib import Path

results_dir = Path(r"c:\Users\aishw\OneDrive\Dokumen\nn_simulator\pipeline_v2\results")
dx_metrics_dir = Path(r"c:\Users\aishw\OneDrive\Dokumen\nn_simulator\outputs\metrics")

tasks = {
    'MNIST-10': results_dir / 'metrics_mnist.csv',
    'NARMA10': results_dir / 'metrics_narma10.csv',
    'Mackey-Glass': results_dir / 'metrics_mackey_glass.csv',
    'DX (tau=5)': dx_metrics_dir / 'metrics_dx_tau5.csv',
    'DX (tau=10)': dx_metrics_dir / 'metrics_dx_tau10.csv'
}

print("MI_in Statistics across Tasks:")
for task, path in tasks.items():
    if path.exists():
        df = pd.read_csv(path)
        if 'MI_in' in df.columns:
            mi_in = df['MI_in']
            mean_val = mi_in.mean()
            std_val = mi_in.std()
            max_val = mi_in.max()
            max_idx = mi_in.idxmax()
            
            threshold = mean_val + 2 * std_val
            outliers = df[df['MI_in'] > threshold].index.tolist()
            
            print(f"\n[{task}]")
            print(f"  Mean: {mean_val:.4f}, Std: {std_val:.4f}")
            print(f"  Max:  {max_val:.4f} (Electrode {max_idx})")
            print(f"  Outliers (> mean+2*std): {outliers}")
        else:
            print(f"\n[{task}] MI_in column missing!")
    else:
        print(f"\n[{task}] File missing: {path}")
