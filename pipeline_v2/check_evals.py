import json
import os

results_dir = r"c:\Users\aishw\OneDrive\Dokumen\nn_simulator\pipeline_v2\results"
k_values = [3, 5, 8, 16]
tasks_mapping = {
    'MNIST-10': ('mnist', 'standard'),
    'NARMA10': ('narma10', 'linear'), # We can also check expanded_linear, let's just use linear for the table or just the presence
    'Mackey-Glass': ('mackey_glass', 'standard'),
}

print("| Task | k=3 | k=5 | k=8 | k=16 |")
print("| ---- | --- | --- | --- | ---- |")

for task_name, (key1, key2) in tasks_mapping.items():
    row = [task_name]
    for k in k_values:
        file_path = os.path.join(results_dir, f"perf_k{k}.json")
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                data = json.load(f)
                if key1 in data and key2 in data[key1]:
                    if 'it_top5' in data[key1][key2]:
                        perf = data[key1][key2]['it_top5'].get('performance', 'N/A')
                        if isinstance(perf, float):
                            row.append(f"{perf:.4f}")
                        else:
                            row.append(f"{perf}")
                    else:
                        row.append("N/A")
                else:
                    row.append("Missing")
        else:
            row.append("No file")
    print("| " + " | ".join(row) + " |")

# DX is missing from pipeline_v2 entirely
print("| Delayed XOR (tau=5) | Missing | Missing | Missing | Missing |")
print("| Delayed XOR (tau=10) | Missing | Missing | Missing | Missing |")
