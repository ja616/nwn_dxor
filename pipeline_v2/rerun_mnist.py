import sys
import shutil
import json
from pathlib import Path

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))

# 1. Patch config.TASKS in-memory before importing step modules
import pipeline_v2.config as config
original_tasks = dict(config.TASKS)
config.TASKS = {
    'mnist': original_tasks['mnist']
}

# Now import steps
from pipeline_v2.step1_compute_metrics import compute_metrics
import pipeline_v2.step2_select_electrodes as step2
import pipeline_v2.step3_evaluate as step3
import pipeline_v2.step4_robustness as step4

OUTPUT_DIR = config.OUTPUT_DIR

def safe_merge_json(file_name, key_name='mnist'):
    """Loads existing JSON, loads newly written JSON, updates key_name, and saves merged."""
    file_path = OUTPUT_DIR / file_name
    
    # Load new data (MNIST-only)
    if not file_path.exists():
        print(f"Warning: {file_path} not found after step execution.")
        return
    with open(file_path, 'r') as f:
        new_data = json.load(f)
        
    # Check if backup exists, if so load it
    backup_path = OUTPUT_DIR / f"backup_{file_name}"
    if backup_path.exists():
        with open(backup_path, 'r') as f:
            old_data = json.load(f)
    else:
        old_data = {}
        
    # Merge MNIST key
    if key_name in new_data:
        old_data[key_name] = new_data[key_name]
    else:
        print(f"Warning: key '{key_name}' not found in new data for {file_name}")
        
    # Write back merged
    with open(file_path, 'w') as f:
        json.dump(old_data, f, indent=2)
    print(f"Successfully merged '{key_name}' results into {file_path}")

def backup_file(file_name):
    src = OUTPUT_DIR / file_name
    dst = OUTPUT_DIR / f"backup_{file_name}"
    if src.exists():
        shutil.copy(src, dst)
        print(f"Backed up {file_name} to {dst.name}")
    elif dst.exists():
        dst.unlink()

def restore_backups():
    # Clean up backups
    for f in ['electrode_selections.json', 'performance_results.json', 'robustness_noise.json', 'robustness_dropout.json']:
        backup_path = OUTPUT_DIR / f"backup_{f}"
        if backup_path.exists():
            backup_path.unlink()
            print(f"Removed temporary backup {backup_path.name}")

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
    
    # Keep TASKS patched
    config.TASKS = {
        'mnist': original_tasks['mnist']
    }

def run_mnist_only_pipeline():
    print("=" * 60)
    # Verify dataset exists before starting
    features_path = config.TASKS['mnist']['features']
    if not features_path.exists():
        print(f"ERROR: MNIST features file not found at {features_path}")
        print("Please copy the generated signals (*_mnist.npy) back from SageMaker/Vast before running this script.")
        sys.exit(1)
        
    print(f"Starting MNIST-only re-evaluation using dataset: {features_path}")
    print("=" * 60)

    # Backup existing files to preserve NARMA/MG results
    for f in ['electrode_selections.json', 'performance_results.json', 'robustness_noise.json', 'robustness_dropout.json']:
        backup_file(f)

    # 1. Step 1: Compute metrics
    compute_metrics()

    # 2. Subset Size Study (k = 3, 5, 8, 16)
    subset_sizes = [3, 5, 8, 16]
    for k in subset_sizes:
        print(f"\n{'='*50}\nRUNNING FOR TOP_K = {k}\n{'='*50}")
        set_top_k(k)
        
        # Reload modules to ensure they pick up the new config.TOP_K
        importlib = sys.modules['importlib'] if 'importlib' in sys.modules else __import__('importlib')
        importlib.reload(step2)
        importlib.reload(step3)
        
        # Run selection and evaluation
        step2.select_electrodes()
        safe_merge_json('electrode_selections.json')
        
        step3.evaluate_performance()
        safe_merge_json('performance_results.json')
        
        # Rename and save perf_k{k}.json (which will now have the updated MNIST results merged)
        res_file = OUTPUT_DIR / 'performance_results.json'
        dst_file = OUTPUT_DIR / f'perf_k{k}.json'
        if res_file.exists():
            shutil.copy(res_file, dst_file)
            print(f"Saved merged performance to {dst_file}")

    # 3. Robustness Study (runs at current TOP_K, which is 16 now. We set TOP_K = 5 as requested for robustness)
    print(f"\n{'='*50}\nRUNNING ROBUSTNESS STUDY FOR TOP_K = 5\n{'='*50}")
    set_top_k(5)
    
    # Reload and run selection first to make sure electrode_selections.json has k=5 selections
    importlib = sys.modules['importlib'] if 'importlib' in sys.modules else __import__('importlib')
    importlib.reload(step2)
    step2.select_electrodes()
    safe_merge_json('electrode_selections.json')
    
    importlib.reload(step4)
    
    # Run robustness noise and dropout
    step4.test_noise()
    safe_merge_json('robustness_noise.json')
    
    step4.test_dropout()
    safe_merge_json('robustness_dropout.json')

    # Restore backups clean up
    restore_backups()
    print("\n[OK] MNIST-only evaluation successfully complete.")

if __name__ == '__main__':
    run_mnist_only_pipeline()
