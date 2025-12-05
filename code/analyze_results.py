"""
Analyze compositional corruption results from model evaluations.

This script loads results from evaluate_models.py and computes:
- Clean accuracy baseline
- Per-corruption pair statistics
- Compositional vs additive effects
- Identifies interesting patterns (plateaus, synergies, etc.)

Usage:
    python analyze_results.py --model resnet20
    python analyze_results.py --model vgg16
    python analyze_results.py --compare  # Compare all models
"""

import json
import argparse
from pathlib import Path
import numpy as np
from collections import defaultdict


def load_results(model_name, results_dir="results/full_grid"):
    """Load all results for a given model."""
    model_dir = Path(results_dir) / model_name
    results_file = model_dir / "all_results.json"

    if not results_file.exists():
        raise FileNotFoundError(f"Results not found: {results_file}")

    with open(results_file) as f:
        results = json.load(f)

    print(f"\n{'='*70}")
    print(f"Loaded {len(results)} results for {model_name}")
    print(f"{'='*70}")

    return results


def analyze_clean_accuracy(results):
    """Extract clean accuracy (severity 0.0, 0.0)."""
    clean = [r for r in results if r['severity1'] == 0.0 and r['severity2'] == 0.0]

    if not clean:
        print("⚠ Warning: No clean accuracy results found!")
        return None

    # Should all be the same
    clean_acc = clean[0]['accuracy']

    print(f"\n📊 Clean Accuracy (no corruptions):")
    print(f"   {clean_acc:.4f} ({clean_acc*100:.2f}%)")

    # Verify all clean results are the same
    if len(set(r['accuracy'] for r in clean)) > 1:
        print(f"   ⚠ Warning: Clean accuracy varies across pairs!")
        for r in clean:
            print(f"     {r['pair_name']}: {r['accuracy']:.4f}")

    return clean_acc


def analyze_by_corruption_pair(results):
    """Analyze results grouped by corruption pair."""
    by_pair = defaultdict(list)

    for r in results:
        by_pair[r['pair_name']].append(r)

    print(f"\n📊 Results by Corruption Pair:")
    print(f"{'Pair':<25} {'Count':<8} {'Min Acc':<10} {'Max Acc':<10} {'Avg Acc':<10}")
    print("-" * 70)

    pair_stats = {}
    for pair in sorted(by_pair.keys()):
        accs = [r['accuracy'] for r in by_pair[pair]]
        stats = {
            'count': len(accs),
            'min': min(accs),
            'max': max(accs),
            'mean': np.mean(accs),
            'std': np.std(accs)
        }
        pair_stats[pair] = stats

        print(f"{pair:<25} {stats['count']:<8} {stats['min']:.4f}    {stats['max']:.4f}    {stats['mean']:.4f}")

    return pair_stats, by_pair


def find_single_corruption_baselines(results):
    """
    Extract results where only one corruption is applied (severity1 > 0, severity2 = 0 OR vice versa).
    These serve as baselines for comparing compositional effects.
    """
    single_corruptions = defaultdict(lambda: defaultdict(list))

    for r in results:
        # Only first corruption
        if r['severity1'] > 0 and r['severity2'] == 0.0:
            corruption_name = r['pair_name'].split('_')[0]  # e.g., "blur" from "blur_noise"
            single_corruptions[corruption_name][r['severity1']].append(r['accuracy'])

        # Only second corruption
        elif r['severity1'] == 0.0 and r['severity2'] > 0:
            corruption_name = r['pair_name'].split('_')[1]  # e.g., "noise" from "blur_noise"
            single_corruptions[corruption_name][r['severity2']].append(r['accuracy'])

    # Average across pairs for each corruption
    baselines = {}
    for corruption in single_corruptions:
        baselines[corruption] = {}
        for severity in single_corruptions[corruption]:
            baselines[corruption][severity] = np.mean(single_corruptions[corruption][severity])

    print(f"\n📊 Single Corruption Baselines:")
    for corruption in sorted(baselines.keys()):
        print(f"\n  {corruption}:")
        for severity in sorted(baselines[corruption].keys()):
            acc = baselines[corruption][severity]
            print(f"    severity {severity:.2f}: {acc:.4f} ({acc*100:.2f}%)")

    return baselines


def analyze_compositional_effects(results, baselines):
    """
    Compare compositional (both corruptions) vs additive expectations.

    Additive model: accuracy_expected = min(acc_corruption1, acc_corruption2)
    If actual < expected: synergistic degradation
    If actual > expected: one corruption partially masks the other
    """
    print(f"\n📊 Compositional vs Additive Effects:")
    print(f"\nLooking for cases where composition differs from simple addition...")

    compositional_results = []

    for r in results:
        # Skip single corruptions and clean
        if r['severity1'] == 0.0 or r['severity2'] == 0.0:
            continue

        pair_name = r['pair_name']
        corruption1, corruption2 = pair_name.split('_')

        # Get baseline accuracies for each corruption individually
        if corruption1 in baselines and r['severity1'] in baselines[corruption1]:
            acc1 = baselines[corruption1][r['severity1']]
        else:
            continue

        if corruption2 in baselines and r['severity2'] in baselines[corruption2]:
            acc2 = baselines[corruption2][r['severity2']]
        else:
            continue

        # Additive model: expect worst of the two
        expected_acc = min(acc1, acc2)
        actual_acc = r['accuracy']

        # Compute difference
        diff = actual_acc - expected_acc

        compositional_results.append({
            'pair': pair_name,
            'severity1': r['severity1'],
            'severity2': r['severity2'],
            'corruption1_acc': acc1,
            'corruption2_acc': acc2,
            'expected_acc': expected_acc,
            'actual_acc': actual_acc,
            'diff': diff,
            'synergy_factor': diff / expected_acc if expected_acc > 0 else 0
        })

    # Sort by synergy factor (most negative = strongest synergy)
    compositional_results.sort(key=lambda x: x['synergy_factor'])

    print(f"\n🔥 Top 10 Strongest Synergistic Degradations:")
    print(f"   (actual accuracy much worse than expected)")
    print(f"\n{'Pair':<25} {'Sev1':<6} {'Sev2':<6} {'Exp Acc':<10} {'Actual':<10} {'Diff':<10}")
    print("-" * 80)
    for i, r in enumerate(compositional_results[:10]):
        print(f"{r['pair']:<25} {r['severity1']:<6.2f} {r['severity2']:<6.2f} "
              f"{r['expected_acc']:.4f}    {r['actual_acc']:.4f}    {r['diff']:.4f}")

    print(f"\n✨ Top 10 Masking Effects:")
    print(f"   (actual accuracy better than expected)")
    print(f"\n{'Pair':<25} {'Sev1':<6} {'Sev2':<6} {'Exp Acc':<10} {'Actual':<10} {'Diff':<10}")
    print("-" * 80)
    for i, r in enumerate(compositional_results[-10:]):
        print(f"{r['pair']:<25} {r['severity1']:<6.2f} {r['severity2']:<6.2f} "
              f"{r['expected_acc']:.4f}    {r['actual_acc']:.4f}    {r['diff']:.4f}")

    return compositional_results


def find_plateaus(results, by_pair):
    """
    Look for plateau effects: regions where increasing severity doesn't decrease accuracy.
    Your Phase 1 found plateau around severity 0.21 for blur.
    """
    print(f"\n📊 Searching for Plateau Effects...")
    print(f"   (regions where accuracy doesn't degrade with increasing severity)")

    plateaus = []

    for pair_name, pair_results in by_pair.items():
        # Group by severity2, sort by severity1
        for sev2 in np.unique([r['severity2'] for r in pair_results]):
            subset = [r for r in pair_results if r['severity2'] == sev2]
            subset.sort(key=lambda x: x['severity1'])

            # Look for increasing accuracy despite increasing severity
            for i in range(len(subset) - 2):
                if (subset[i+1]['accuracy'] > subset[i]['accuracy'] and
                    subset[i+2]['accuracy'] > subset[i+1]['accuracy']):
                    plateaus.append({
                        'pair': pair_name,
                        'severity1_range': (subset[i]['severity1'], subset[i+2]['severity1']),
                        'severity2': sev2,
                        'acc_change': subset[i+2]['accuracy'] - subset[i]['accuracy']
                    })

    if plateaus:
        print(f"\n   Found {len(plateaus)} potential plateau regions:")
        for p in plateaus[:5]:  # Show top 5
            print(f"     {p['pair']}: sev1={p['severity1_range']}, sev2={p['severity2']:.2f}, "
                  f"acc change: +{p['acc_change']:.4f}")
    else:
        print(f"   No clear plateaus found in this dataset.")

    return plateaus


def generate_summary_stats(results, model_name):
    """Generate overall summary statistics."""
    all_accs = [r['accuracy'] for r in results]

    summary = {
        'model': model_name,
        'total_evaluations': len(results),
        'overall_min': min(all_accs),
        'overall_max': max(all_accs),
        'overall_mean': np.mean(all_accs),
        'overall_std': np.std(all_accs),
        'overall_median': np.median(all_accs)
    }

    print(f"\n📊 Overall Summary for {model_name}:")
    print(f"   Total evaluations: {summary['total_evaluations']}")
    print(f"   Accuracy range: {summary['overall_min']:.4f} - {summary['overall_max']:.4f}")
    print(f"   Mean: {summary['overall_mean']:.4f} ± {summary['overall_std']:.4f}")
    print(f"   Median: {summary['overall_median']:.4f}")

    return summary


def save_analysis(results, analysis_data, model_name, output_dir="results/analysis"):
    """Save analysis results to JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{model_name}_analysis.json"

    with open(output_file, 'w') as f:
        json.dump(analysis_data, f, indent=2)

    print(f"\n✓ Analysis saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Analyze compositional corruption results")
    parser.add_argument('--model', type=str, help='Model name (resnet20, vgg16, wideresnet)')
    parser.add_argument('--results_dir', type=str, default='results/full_grid',
                        help='Directory containing results')
    parser.add_argument('--compare', action='store_true',
                        help='Compare all available models')

    args = parser.parse_args()

    if args.compare:
        # Find all available models
        results_dir = Path(args.results_dir)
        models = [d.name for d in results_dir.iterdir() if d.is_dir()]
        print(f"Found models: {models}")

        # Analyze each
        all_summaries = {}
        for model in models:
            try:
                print(f"\n{'='*70}")
                print(f"ANALYZING {model.upper()}")
                print(f"{'='*70}")

                results = load_results(model, args.results_dir)
                clean_acc = analyze_clean_accuracy(results)
                pair_stats, by_pair = analyze_by_corruption_pair(results)
                baselines = find_single_corruption_baselines(results)
                compositional = analyze_compositional_effects(results, baselines)
                plateaus = find_plateaus(results, by_pair)
                summary = generate_summary_stats(results, model)

                all_summaries[model] = summary
            except Exception as e:
                print(f"⚠ Error analyzing {model}: {e}")

        # Cross-model comparison
        print(f"\n{'='*70}")
        print(f"CROSS-MODEL COMPARISON")
        print(f"{'='*70}")
        print(f"\n{'Model':<15} {'Clean Acc':<12} {'Min Acc':<12} {'Mean Acc':<12} {'Robustness':<12}")
        print("-" * 70)
        for model, stats in all_summaries.items():
            robustness = stats['overall_mean'] / stats['overall_max'] if stats['overall_max'] > 0 else 0
            print(f"{model:<15} {stats['overall_max']:.4f}      {stats['overall_min']:.4f}      "
                  f"{stats['overall_mean']:.4f}      {robustness:.4f}")

    elif args.model:
        results = load_results(args.model, args.results_dir)

        clean_acc = analyze_clean_accuracy(results)
        pair_stats, by_pair = analyze_by_corruption_pair(results)
        baselines = find_single_corruption_baselines(results)
        compositional = analyze_compositional_effects(results, baselines)
        plateaus = find_plateaus(results, by_pair)
        summary = generate_summary_stats(results, args.model)

        # Save analysis
        analysis_data = {
            'summary': summary,
            'clean_accuracy': clean_acc,
            'pair_statistics': {k: dict(v) for k, v in pair_stats.items()},
            'single_corruption_baselines': baselines,
            'compositional_effects': compositional[:20],  # Top 20
            'plateaus': plateaus
        }
        save_analysis(results, analysis_data, args.model)

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
