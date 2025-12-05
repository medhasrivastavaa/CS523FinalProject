"""
Compute all metrics defined in Milestone 2:
1. Top-1 Accuracy (already computed during evaluation)
2. Mean Corruption Error (MCE) - normalized against AlexNet baseline
3. Corruption Plateau Point (CPP) - severity threshold where accuracy < ε
4. Compositional Robustness Score (CRS) - novel metric showing interaction effects

Usage:
    python code/compute_milestone_metrics.py --model resnet20
    python code/compute_milestone_metrics.py --all  # All models

Author: CS523 Fall 2025 Project Team
"""

import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict


# AlexNet baseline errors from CIFAR-10-C (Hendrycks & Dietterich, 2019)
# These are error rates (1 - accuracy) for AlexNet on CIFAR-10-C
ALEXNET_BASELINE = {
    'blur': 0.451,  # Gaussian blur
    'noise': 0.583,  # Gaussian noise
    'brightness': 0.237,  # Brightness
    'saturation': 0.248,  # Saturation (estimated from CIFAR-10-C)
}


def load_results(model_name, results_dir="results"):
    """Load all results for a model."""
    model_dir = Path(results_dir) / model_name
    results_file = model_dir / "all_results.json"

    if not results_file.exists():
        raise FileNotFoundError(f"Results not found: {results_file}")

    with open(results_file) as f:
        results = json.load(f)

    print(f"Loaded {len(results)} results for {model_name}")
    return results


def compute_single_corruption_accuracies(results):
    """
    Extract accuracies for single corruptions (one severity > 0, other = 0).
    Returns dict: corruption_name -> {severity: accuracy}
    """
    single_corruptions = defaultdict(lambda: defaultdict(list))

    for r in results:
        # Only first corruption
        if r['severity1'] > 0 and r['severity2'] == 0.0:
            corruption1 = r['corruption1']
            single_corruptions[corruption1][r['severity1']].append(r['accuracy'])

        # Only second corruption
        elif r['severity1'] == 0.0 and r['severity2'] > 0:
            corruption2 = r['corruption2']
            single_corruptions[corruption2][r['severity2']].append(r['accuracy'])

    # Average across pairs
    baselines = {}
    for corruption in single_corruptions:
        baselines[corruption] = {}
        for severity in single_corruptions[corruption]:
            baselines[corruption][severity] = np.mean(single_corruptions[corruption][severity])

    return baselines


def compute_mce(single_corruptions, model_name):
    """
    Mean Corruption Error (MCE) - Milestone 2 Metric #2

    MCE = (1/T) * Σ(E_t / E_AlexNet_t)

    where E_t is model's error on corruption t,
    and E_AlexNet_t is reference error from CIFAR-10-C.

    Lower MCE = more robust model
    """
    print(f"\n{'='*70}")
    print(f"METRIC 2: Mean Corruption Error (MCE)")
    print(f"{'='*70}")

    normalized_errors = []

    for corruption in single_corruptions:
        if corruption not in ALEXNET_BASELINE:
            print(f"⚠ Warning: No AlexNet baseline for {corruption}, skipping")
            continue

        # Average error across all severities
        errors = [1.0 - acc for acc in single_corruptions[corruption].values()]
        avg_error = np.mean(errors)

        # Normalize by AlexNet baseline
        alexnet_error = ALEXNET_BASELINE[corruption]
        normalized_error = avg_error / alexnet_error

        normalized_errors.append(normalized_error)

        print(f"  {corruption:>12}: error={avg_error:.4f}, normalized={normalized_error:.4f}")

    mce = np.mean(normalized_errors)

    print(f"\n  MCE ({model_name}): {mce:.4f}")
    print(f"  Interpretation: {mce:.4f}× AlexNet's error")
    if mce < 1.0:
        print(f"  → {model_name} is MORE robust than AlexNet")
    else:
        print(f"  → {model_name} is LESS robust than AlexNet")

    return mce


def compute_cpp(single_corruptions, epsilon=0.4, model_name=""):
    """
    Corruption Plateau Point (CPP) - Milestone 2 Metric #3

    CPP: s* = min{s : A(s) < ε}

    The minimum severity where accuracy drops below threshold ε.
    We use ε=0.4 (40%) as in Milestone 2.
    """
    print(f"\n{'='*70}")
    print(f"METRIC 3: Corruption Plateau Point (CPP)")
    print(f"{'='*70}")
    print(f"Threshold (ε): {epsilon} ({epsilon*100:.0f}%)")
    print(f"CPP = minimum severity where accuracy < ε\n")

    cpp_values = {}

    for corruption in sorted(single_corruptions.keys()):
        severities = sorted(single_corruptions[corruption].keys())

        # Find first severity where accuracy < epsilon
        cpp = None
        for sev in severities:
            acc = single_corruptions[corruption][sev]
            if acc < epsilon:
                cpp = sev
                break

        if cpp is None:
            # Never dropped below threshold
            cpp = max(severities) if severities else 1.0
            status = f"(never dropped below {epsilon})"
        else:
            status = f"(drops to {single_corruptions[corruption][cpp]:.2%})"

        cpp_values[corruption] = cpp
        print(f"  {corruption:>12}: CPP = {cpp:.3f} {status}")

    # Average CPP across corruptions
    avg_cpp = np.mean(list(cpp_values.values()))
    print(f"\n  Average CPP: {avg_cpp:.3f}")
    print(f"  Interpretation: Model 'breaks' at ~{avg_cpp:.3f} severity")

    return cpp_values, avg_cpp


def compute_crs_v2(results, single_corruptions, threshold=0.4):
    """
    CRS-v2: Weighted Compositional Robustness Score - IMPROVED NOVEL METRIC

    CRS-v2 = w(A_min) × [A_pair(s1, s2) / (A_indiv(s1) × A_indiv(s2))]

    Where:
    - w(A_min) = weight based on practical relevance
    - A_min = min(A_indiv(s1), A_indiv(s2))
    - Weight function: w(A_min) = 1.0 if A_min >= threshold, else A_min/threshold

    This addresses CRS limitation: interactions at catastrophically low accuracy
    (e.g., blur+noise at 10-16%) are down-weighted, while interactions at
    usable accuracy levels (e.g., brightness+saturation at 70-74%) receive
    full weight.

    Values:
    - CRS-v2 ≈ 1: Corruptions act independently (weighted)
    - CRS-v2 < 1: Synergistic degradation (weighted)
    - CRS-v2 > 1: Masking effect (weighted)
    """
    print(f"\n{'='*70}")
    print(f"METRIC 4: CRS-v2 (Weighted Compositional Robustness Score)")
    print(f"{'='*70}")
    print(f"Formula: CRS-v2 = w(A_min) × [A_pair / (A_indiv(s1) × A_indiv(s2))]")
    print(f"  where w(A_min) = 1.0 if A_min >= {threshold}, else A_min/{threshold}")
    print(f"  (Weights practical relevance: high baseline acc = full weight)\n")
    print(f"  CRS-v2 ≈ 1.0: Independent effects")
    print(f"  CRS-v2 < 1.0: Synergistic degradation")
    print(f"  CRS-v2 > 1.0: Masking effect")
    print(f"  Weight: Importance of this interaction (1.0 = fully relevant)\n")

    crs_results = []

    for r in results:
        # Skip single corruptions and clean
        if r['severity1'] == 0.0 or r['severity2'] == 0.0:
            continue

        corruption1 = r['corruption1']
        corruption2 = r['corruption2']
        sev1 = r['severity1']
        sev2 = r['severity2']

        # Get individual accuracies
        if corruption1 not in single_corruptions or sev1 not in single_corruptions[corruption1]:
            continue
        if corruption2 not in single_corruptions or sev2 not in single_corruptions[corruption2]:
            continue

        acc1 = single_corruptions[corruption1][sev1]
        acc2 = single_corruptions[corruption2][sev2]
        acc_pair = r['accuracy']

        # Compute baseline CRS
        expected_acc = acc1 * acc2

        if expected_acc > 0:
            crs_base = acc_pair / expected_acc
        else:
            crs_base = 0.0

        # Compute weight based on minimum individual accuracy
        a_min = min(acc1, acc2)
        if a_min >= threshold:
            weight = 1.0
        else:
            weight = a_min / threshold

        # Compute weighted CRS-v2
        crs_v2 = weight * crs_base

        crs_results.append({
            'pair': r['pair_name'],
            'corruption1': corruption1,
            'corruption2': corruption2,
            'severity1': sev1,
            'severity2': sev2,
            'acc1': acc1,
            'acc2': acc2,
            'expected_acc': expected_acc,
            'actual_acc': acc_pair,
            'a_min': a_min,
            'weight': weight,
            'crs_base': crs_base,
            'crs_v2': crs_v2
        })

    # Sort by CRS-v2
    crs_results.sort(key=lambda x: x['crs_v2'])

    # Print top synergies (lowest CRS-v2)
    print(f"🔥 Top 10 Strongest Synergies (CRS-v2 << 1, High Relevance):")
    print(f"{'Pair':<25} {'Sev1':>6} {'Sev2':>6} {'Expected':>9} {'Actual':>9} {'Weight':>7} {'CRS-v2':>8}")
    print("-" * 90)
    for r in crs_results[:10]:
        print(f"{r['pair']:<25} {r['severity1']:>6.2f} {r['severity2']:>6.2f} "
              f"{r['expected_acc']:>9.4f} {r['actual_acc']:>9.4f} {r['weight']:>7.3f} {r['crs_v2']:>8.3f}")

    # Print top masking effects (highest CRS-v2), but filter by relevance
    relevant_masking = [r for r in crs_results if r['weight'] >= 0.5]
    relevant_masking.sort(key=lambda x: x['crs_v2'], reverse=True)

    print(f"\n✨ Top 10 Masking Effects (CRS-v2 > 1, Weight >= 0.5):")
    print(f"{'Pair':<25} {'Sev1':>6} {'Sev2':>6} {'Expected':>9} {'Actual':>9} {'Weight':>7} {'CRS-v2':>8}")
    print("-" * 90)
    for r in relevant_masking[:10]:
        print(f"{r['pair']:<25} {r['severity1']:>6.2f} {r['severity2']:>6.2f} "
              f"{r['expected_acc']:>9.4f} {r['actual_acc']:>9.4f} {r['weight']:>7.3f} {r['crs_v2']:>8.3f}")

    # Overall statistics
    all_crs_v2 = [r['crs_v2'] for r in crs_results]
    mean_crs_v2 = np.mean(all_crs_v2)
    median_crs_v2 = np.median(all_crs_v2)

    # Also compute stats for high-relevance cases only
    high_relevance = [r for r in crs_results if r['weight'] >= 0.75]
    if high_relevance:
        mean_crs_v2_relevant = np.mean([r['crs_v2'] for r in high_relevance])
    else:
        mean_crs_v2_relevant = 0.0

    print(f"\n📊 CRS-v2 Statistics:")
    print(f"  Mean CRS-v2 (all): {mean_crs_v2:.3f}")
    print(f"  Mean CRS-v2 (weight >= 0.75): {mean_crs_v2_relevant:.3f}")
    print(f"  Median CRS-v2: {median_crs_v2:.3f}")
    print(f"  Min CRS-v2: {min(all_crs_v2):.3f} (strongest weighted synergy)")
    print(f"  Max CRS-v2: {max(all_crs_v2):.3f} (strongest weighted masking)")

    print(f"\n📊 Relevance Distribution:")
    high_weight = sum(1 for r in crs_results if r['weight'] >= 0.75)
    mid_weight = sum(1 for r in crs_results if 0.25 <= r['weight'] < 0.75)
    low_weight = sum(1 for r in crs_results if r['weight'] < 0.25)
    print(f"  High relevance (w >= 0.75): {high_weight} cases ({high_weight/len(crs_results)*100:.1f}%)")
    print(f"  Mid relevance (0.25 <= w < 0.75): {mid_weight} cases ({mid_weight/len(crs_results)*100:.1f}%)")
    print(f"  Low relevance (w < 0.25): {low_weight} cases ({low_weight/len(crs_results)*100:.1f}%)")

    if mean_crs_v2_relevant < 1.0:
        print(f"\n  Overall (high relevance): Synergistic degradation dominates")
    else:
        print(f"\n  Overall (high relevance): Masking effects dominate")

    return crs_results, mean_crs_v2


def compute_all_metrics(model_name, results_dir="results"):
    """Compute all Milestone 2 metrics for a model."""
    print(f"\n{'='*70}")
    print(f"MILESTONE 2 METRICS - {model_name.upper()}")
    print(f"{'='*70}")

    # Load results
    results = load_results(model_name, results_dir)

    # Get clean accuracy
    clean = [r for r in results if r['severity1'] == 0.0 and r['severity2'] == 0.0]
    clean_acc = clean[0]['accuracy'] if clean else 0.0

    print(f"\nMETRIC 1: Top-1 Accuracy (Clean): {clean_acc:.4f} ({clean_acc*100:.2f}%)")

    # Extract single corruption baselines
    single_corruptions = compute_single_corruption_accuracies(results)

    # Compute all metrics
    mce = compute_mce(single_corruptions, model_name)
    cpp_values, avg_cpp = compute_cpp(single_corruptions, epsilon=0.4, model_name=model_name)
    crs_results, mean_crs_v2 = compute_crs_v2(results, single_corruptions, threshold=0.4)

    # Summary
    metrics_summary = {
        'model': model_name,
        'clean_accuracy': clean_acc,
        'mce': mce,
        'cpp_values': cpp_values,
        'average_cpp': avg_cpp,
        'mean_crs_v2': mean_crs_v2,
        'crs_v2_results': crs_results
    }

    # Save
    output_dir = Path("results/analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{model_name}_milestone_metrics.json"

    with open(output_file, 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\n{'='*70}")
    print(f"SUMMARY - {model_name.upper()}")
    print(f"{'='*70}")
    print(f"  Clean Accuracy:  {clean_acc:.4f}")
    print(f"  MCE:             {mce:.4f} ({'more' if mce < 1.0 else 'less'} robust than AlexNet)")
    print(f"  Average CPP:     {avg_cpp:.3f} (breaks at ~{avg_cpp:.1%} severity)")
    print(f"  Mean CRS-v2:     {mean_crs_v2:.3f} (weighted compositional score)")
    print(f"\n✓ Metrics saved to: {output_file}")

    return metrics_summary


def main():
    parser = argparse.ArgumentParser(description="Compute Milestone 2 metrics")
    parser.add_argument('--model', type=str, help='Model name (resnet20, vgg16, mobilenetv2)')
    parser.add_argument('--all', action='store_true', help='Compute for all models')
    parser.add_argument('--results_dir', type=str, default='results', help='Results directory')

    args = parser.parse_args()

    if args.all:
        models = ['resnet20', 'vgg16', 'mobilenetv2']
        all_metrics = {}

        for model in models:
            try:
                metrics = compute_all_metrics(model, args.results_dir)
                all_metrics[model] = metrics
            except Exception as e:
                print(f"⚠ Error processing {model}: {e}")

        # Cross-model comparison
        print(f"\n{'='*70}")
        print(f"CROSS-MODEL COMPARISON")
        print(f"{'='*70}")
        print(f"{'Model':<15} {'Clean Acc':>10} {'MCE':>8} {'Avg CPP':>10} {'Mean CRS-v2':>12}")
        print("-" * 72)

        for model in models:
            if model in all_metrics:
                m = all_metrics[model]
                print(f"{model:<15} {m['clean_accuracy']:>10.4f} {m['mce']:>8.3f} "
                      f"{m['average_cpp']:>10.3f} {m['mean_crs_v2']:>12.3f}")

    elif args.model:
        compute_all_metrics(args.model, args.results_dir)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
