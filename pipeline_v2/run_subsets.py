import sys
import shutil
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pipeline_v2.config as config
from pipeline_v2.step1_compute_metrics import compute_metrics
from pipeline_v2.step2_select_electrodes import select_electrodes
from pipeline_v2.step3_evaluate import evaluate_performance
import json

def set_top_k(k):
    # This edits the config.py file directly to permanently change TOP_K during the run
    config_file = Path(config.__file__)
    with open(config_file, 'r') as f:
        content = f.read()
    
    import re
    content = re.sub(r'TOP_K\s*=\s*\d+', f'TOP_K        = {k}', content)
    
    with open(config_file, 'w') as f:
        f.write(content)
    
    # Reload config in the currently loaded modules
    import importlib
    importlib.reload(config)

def run_subsets():
    subset_sizes = [3, 5, 8, 16]
    for k in subset_sizes:
        print(f"\n{'='*50}\nRUNNING FOR TOP_K = {k}\n{'='*50}")
        set_top_k(k)
        
        # We need to reload the modules to ensure they pick up the new config.TOP_K
        import pipeline_v2.step2_select_electrodes as step2
        import pipeline_v2.step3_evaluate as step3
        import importlib
        importlib.reload(step2)
        importlib.reload(step3)
        
        compute_metrics()
        step2.select_electrodes()
        step3.evaluate_performance()
        
        # Rename output
        res_file = config.OUTPUT_DIR / 'performance_results.json'
        dst_file = config.OUTPUT_DIR / f'perf_k{k}.json'
        if res_file.exists():
            shutil.copy(res_file, dst_file)
            print(f"Saved to {dst_file}")

    print("\n[DONE] Finished running all subset sizes.")

if __name__ == '__main__':
    run_subsets()
