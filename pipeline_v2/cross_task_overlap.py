import json
import os
from pathlib import Path
import itertools

pipeline_v2_results = Path(r"c:\Users\aishw\OneDrive\Dokumen\nn_simulator\pipeline_v2\results\performance_results.json")
dx_tau5_subsets = Path(r"c:\Users\aishw\OneDrive\Dokumen\nn_simulator\outputs\dx_online\electrode_subsets_tau5.json")
dx_tau10_subsets = Path(r"c:\Users\aishw\OneDrive\Dokumen\nn_simulator\outputs\dx_online\electrode_subsets_tau10.json")

def jaccard(set1, set2):
    return len(set1.intersection(set2)) / len(set1.union(set2)) if len(set1.union(set2)) > 0 else 0

top5_subsets = {}

# Load MNIST, NARMA10, Mackey-Glass
with open(pipeline_v2_results, 'r') as f:
    data = json.load(f)
    top5_subsets['MNIST'] = set(data['mnist']['standard']['it_top5']['indices'][:5])
    top5_subsets['NARMA10'] = set(data['narma10']['expanded_linear']['it_top5']['indices'][:5])
    top5_subsets['Mackey-Glass'] = set(data['mackey_glass']['standard']['it_top5']['indices'][:5])

# Load DX
with open(dx_tau5_subsets, 'r') as f:
    data = json.load(f)
    top5_subsets['DX (tau=5)'] = set(data['top5_readout']['indices'][:5])

with open(dx_tau10_subsets, 'r') as f:
    data = json.load(f)
    top5_subsets['DX (tau=10)'] = set(data['top5_readout']['indices'][:5])

print("Top-5 Subsets:")
for task, subset in top5_subsets.items():
    print(f"{task}: {sorted(list(subset))}")

print("\nJaccard Similarities:")
avg_overlap = {task: [] for task in top5_subsets.keys()}

for task1, task2 in itertools.combinations(top5_subsets.keys(), 2):
    sim = jaccard(top5_subsets[task1], top5_subsets[task2])
    print(f"{task1} vs {task2}: {sim:.3f}")
    avg_overlap[task1].append(sim)
    avg_overlap[task2].append(sim)

print("\nAverage Overlap (Adaptivity):")
for task, overlaps in avg_overlap.items():
    print(f"{task}: {sum(overlaps)/len(overlaps):.3f}")

print("\nElectrode Counts:")
electrode_counts = {}
for subset in top5_subsets.values():
    for el in subset:
        electrode_counts[el] = electrode_counts.get(el, 0) + 1

universal = sorted([el for el, count in electrode_counts.items() if count >= 3])
print(f"Universal Electrodes (>= 3 tasks): {universal}")
for el, count in sorted(electrode_counts.items()):
    print(f"Electrode {el}: {count} tasks")
