"""
Pipeline V2 -- Master Runner
=============================
Runs the entire pipeline end-to-end in correct order.

Usage:
    python run_all.py              # Run everything
    python run_all.py --from 3     # Resume from step 3
    python run_all.py --only 1 2   # Run only steps 1 and 2
"""
import sys
import argparse
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))


def run_step(step_num, desc, func):
    print(f"\n{'#' * 70}")
    print(f"# STEP {step_num}: {desc}")
    print(f"{'#' * 70}")
    t0 = time.time()
    func()
    elapsed = time.time() - t0
    print(f"\n[TIME]  Step {step_num} took {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Pipeline V2 -- Master Runner")
    parser.add_argument('--from', dest='from_step', type=int, default=1,
                        help='Start from this step number')
    parser.add_argument('--only', nargs='+', type=int, default=None,
                        help='Run only these step numbers')
    args = parser.parse_args()

    steps = {
        1: ("Compute IT Metrics (leak-free)",
            lambda: __import__('pipeline_v2.step1_compute_metrics', fromlist=['compute_metrics']).compute_metrics()),
        2: ("Select Electrodes",
            lambda: __import__('pipeline_v2.step2_select_electrodes', fromlist=['select_electrodes']).select_electrodes()),
        3: ("Evaluate Performance (Online RLS)",
            lambda: __import__('pipeline_v2.step3_evaluate', fromlist=['evaluate_performance']).evaluate_performance()),
        4: ("Robustness Testing (Noise + Dropout)",
            lambda: (
                __import__('pipeline_v2.step4_robustness', fromlist=['test_noise']).test_noise(),
                __import__('pipeline_v2.step4_robustness', fromlist=['test_dropout']).test_dropout(),
            )),
        5: ("Selection Stability + Topology Analysis",
            lambda: (
                __import__('pipeline_v2.step5_stability_topology', fromlist=['test_selection_stability']).test_selection_stability(),
                __import__('pipeline_v2.step5_stability_topology', fromlist=['topology_analysis']).topology_analysis(),
            )),
        6: ("Generate Report & Plots",
            lambda: __import__('pipeline_v2.step6_report', fromlist=['generate_report']).generate_report()),
    }

    to_run = list(steps.keys())
    if args.only:
        to_run = args.only
    else:
        to_run = [s for s in to_run if s >= args.from_step]

    total_t0 = time.time()
    print("=" * 70)
    print("PIPELINE V2 -- CLEAN END-TO-END RUN")
    print(f"Steps to run: {to_run}")
    print("=" * 70)

    for step_num in to_run:
        if step_num not in steps:
            print(f"[WARN] Unknown step {step_num}, skipping")
            continue
        desc, func = steps[step_num]
        run_step(step_num, desc, func)

    total_elapsed = time.time() - total_t0
    print(f"\n{'=' * 70}")
    print(f"[OK] PIPELINE COMPLETE -- Total time: {total_elapsed:.1f}s")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
