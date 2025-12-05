"""
Visualizations for Milestone 2 metrics:
1. CRS heatmaps (showing interaction effects)
2. Side-by-side 3-model comparisons for each corruption pair

Usage:
    python code/visualize_crs_and_comparisons.py --all

Author: CS523 Fall 2025 Project Team
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict


def load_metrics(model_name):
    """Load computed metrics for a model."""
    metrics_file = Path("results/analysis") / f"{model_name}_milestone_metrics.json"

    if not metrics_file.exists():
        raise FileNotFoundError(f"Metrics not found: {metrics_file}. Run compute_milestone_metrics.py first.")

    with open(metrics_file) as f:
        metrics = json.load(f)

    return metrics


def load_results(model_name):
    """Load raw results for a model."""
    results_file = Path("results") / model_name / "all_results.json"

    if not results_file.exists():
        raise FileNotFoundError(f"Results not found: {results_file}")

    with open(results_file) as f:
        results = json.load(f)

    return results


def create_crs_heatmap(model_name, pair_name, crs_results):
    """
    Create CRS heatmap for a specific corruption pair.

    CRS values:
    - ~1.0: Independent (yellow)
    - <1.0: Synergistic degradation (red)
    - >1.0: Masking effect (green)
    """
    # Filter for this pair
    pair_data = [r for r in crs_results if r['pair'] == pair_name]

    if not pair_data:
        print(f"⚠ No CRS data for {model_name} - {pair_name}")
        return None

    # Get unique severities
    sev1_vals = sorted(set(r['severity1'] for r in pair_data))
    sev2_vals = sorted(set(r['severity2'] for r in pair_data))

    # Create matrix
    crs_matrix = np.zeros((len(sev2_vals), len(sev1_vals)))

    for r in pair_data:
        i = sev2_vals.index(r['severity2'])
        j = sev1_vals.index(r['severity1'])
        crs_matrix[i, j] = r['crs']

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Custom colormap: red (<1) -> yellow (~1) -> green (>1)
    # But cap at reasonable values for visualization
    vmin = 0.5
    vmax = 2.0
    crs_matrix_clipped = np.clip(crs_matrix, vmin, vmax)

    # Plot heatmap
    im = ax.imshow(crs_matrix_clipped, cmap='RdYlGn', aspect='auto',
                   vmin=vmin, vmax=vmax, origin='lower')

    # Set ticks
    ax.set_xticks(range(len(sev1_vals)))
    ax.set_yticks(range(len(sev2_vals)))
    ax.set_xticklabels([f"{s:.2f}" for s in sev1_vals])
    ax.set_yticklabels([f"{s:.2f}" for s in sev2_vals])

    # Labels
    corruption1, corruption2 = pair_name.split('_')
    ax.set_xlabel(f"{corruption1.capitalize()} Severity", fontsize=12, fontweight='bold')
    ax.set_ylabel(f"{corruption2.capitalize()} Severity", fontsize=12, fontweight='bold')
    ax.set_title(f"Compositional Robustness Score (CRS)\n{model_name.upper()} - {pair_name.replace('_', ' + ').title()}",
                 fontsize=14, fontweight='bold')

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('CRS Value', fontsize=12, fontweight='bold')

    # Add reference line at CRS=1.0
    cbar.ax.axhline(y=1.0, color='black', linestyle='--', linewidth=2)
    cbar.ax.text(1.5, 1.0, 'Independent', fontsize=9, va='center')

    # Add text annotations for interpretation
    textstr = 'CRS < 1.0: Synergy (red)\nCRS ≈ 1.0: Independent (yellow)\nCRS > 1.0: Masking (green)'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)

    plt.tight_layout()

    return fig


def create_sidebyside_comparison(pair_name, models=['resnet20', 'vgg16', 'mobilenetv2']):
    """
    Create side-by-side accuracy heatmaps for 3 models for a given corruption pair.
    This shows that compositional patterns are architecture-invariant.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    corruption1, corruption2 = pair_name.split('_')
    fig.suptitle(f"Architecture-Invariant Compositional Response\n{corruption1.title()} + {corruption2.title()}",
                 fontsize=16, fontweight='bold')

    for idx, model in enumerate(models):
        ax = axes[idx]

        # Load results
        try:
            results = load_results(model)
        except FileNotFoundError:
            ax.text(0.5, 0.5, f'{model}\nNo data', ha='center', va='center',
                   transform=ax.transAxes, fontsize=14)
            ax.set_title(model.upper(), fontweight='bold')
            continue

        # Filter for this pair
        pair_data = [r for r in results if r['pair_name'] == pair_name]

        if not pair_data:
            ax.text(0.5, 0.5, f'{model}\nNo data', ha='center', va='center',
                   transform=ax.transAxes, fontsize=14)
            ax.set_title(model.upper(), fontweight='bold')
            continue

        # Get unique severities
        sev1_vals = sorted(set(r['severity1'] for r in pair_data))
        sev2_vals = sorted(set(r['severity2'] for r in pair_data))

        # Create accuracy matrix
        acc_matrix = np.zeros((len(sev2_vals), len(sev1_vals)))

        for r in pair_data:
            i = sev2_vals.index(r['severity2'])
            j = sev1_vals.index(r['severity1'])
            acc_matrix[i, j] = r['accuracy'] * 100  # Convert to percentage

        # Plot heatmap
        im = ax.imshow(acc_matrix, cmap='RdYlGn', aspect='auto',
                      vmin=0, vmax=100, origin='lower')

        # Set ticks
        ax.set_xticks(range(len(sev1_vals)))
        ax.set_yticks(range(len(sev2_vals)))
        ax.set_xticklabels([f"{s:.2f}" for s in sev1_vals], fontsize=8)
        ax.set_yticklabels([f"{s:.2f}" for s in sev2_vals], fontsize=8)

        # Labels
        ax.set_xlabel(f"{corruption1.capitalize()} Severity", fontsize=10, fontweight='bold')
        if idx == 0:
            ax.set_ylabel(f"{corruption2.capitalize()} Severity", fontsize=10, fontweight='bold')
        ax.set_title(f"{model.upper()}", fontsize=12, fontweight='bold')

        # Colorbar for rightmost plot only
        if idx == 2:
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Accuracy (%)', fontsize=10, fontweight='bold')

    plt.tight_layout()
    return fig


def generate_all_crs_heatmaps():
    """Generate CRS heatmaps for all models and corruption pairs."""
    models = ['resnet20', 'vgg16', 'mobilenetv2']
    pairs = ['blur_brightness', 'blur_noise', 'brightness_saturation', 'noise_brightness']

    output_dir = Path("figures/crs_heatmaps")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"GENERATING CRS HEATMAPS")
    print(f"{'='*70}")

    count = 0
    for model in models:
        try:
            metrics = load_metrics(model)
            crs_results = metrics['crs_results']

            for pair in pairs:
                print(f"Creating CRS heatmap: {model} - {pair}")
                fig = create_crs_heatmap(model, pair, crs_results)

                if fig:
                    output_file = output_dir / f"{model}_{pair}_crs_heatmap.png"
                    fig.savefig(output_file, dpi=300, bbox_inches='tight')
                    plt.close(fig)
                    print(f"  ✓ Saved: {output_file}")
                    count += 1

        except Exception as e:
            print(f"  ⚠ Error for {model}: {e}")

    print(f"\n✓ Generated {count} CRS heatmaps")
    return count


def generate_sidebyside_comparisons():
    """Generate side-by-side 3-model comparison figures for each corruption pair."""
    pairs = ['blur_brightness', 'blur_noise', 'brightness_saturation', 'noise_brightness']

    output_dir = Path("figures/comparisons")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"GENERATING SIDE-BY-SIDE COMPARISONS")
    print(f"{'='*70}")

    count = 0
    for pair in pairs:
        print(f"Creating comparison: {pair}")

        try:
            fig = create_sidebyside_comparison(pair)
            output_file = output_dir / f"{pair}_3model_comparison.png"
            fig.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"  ✓ Saved: {output_file}")
            count += 1

        except Exception as e:
            print(f"  ⚠ Error for {pair}: {e}")

    print(f"\n✓ Generated {count} side-by-side comparison figures")
    return count


def create_crs_summary_figure():
    """Create a summary figure comparing CRS distributions across models."""
    models = ['resnet20', 'vgg16', 'mobilenetv2']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Compositional Robustness Score (CRS) Distributions", fontsize=16, fontweight='bold')

    for idx, model in enumerate(models):
        ax = axes[idx]

        try:
            metrics = load_metrics(model)
            crs_values = [r['crs'] for r in metrics['crs_results']]

            # Histogram
            ax.hist(crs_values, bins=50, color='steelblue', alpha=0.7, edgecolor='black')

            # Add reference line at CRS=1.0
            ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Independent (CRS=1)')

            # Add mean
            mean_crs = np.mean(crs_values)
            ax.axvline(x=mean_crs, color='green', linestyle='-', linewidth=2, label=f'Mean={mean_crs:.2f}')

            ax.set_xlabel('CRS Value', fontsize=11, fontweight='bold')
            ax.set_ylabel('Count', fontsize=11, fontweight='bold')
            ax.set_title(f"{model.upper()}", fontsize=12, fontweight='bold')
            ax.legend()

            # Set x-limit for clarity
            ax.set_xlim(0, 5)

        except Exception as e:
            ax.text(0.5, 0.5, f'{model}\nNo data', ha='center', va='center',
                   transform=ax.transAxes, fontsize=14)
            ax.set_title(model.upper(), fontweight='bold')

    plt.tight_layout()

    output_dir = Path("figures")
    output_file = output_dir / "crs_distribution_comparison.png"
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\n✓ CRS distribution summary saved: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate CRS and comparison visualizations")
    parser.add_argument('--crs', action='store_true', help='Generate CRS heatmaps only')
    parser.add_argument('--compare', action='store_true', help='Generate side-by-side comparisons only')
    parser.add_argument('--all', action='store_true', help='Generate all visualizations')

    args = parser.parse_args()

    total_count = 0

    if args.all or args.crs:
        total_count += generate_all_crs_heatmaps()

    if args.all or args.compare:
        total_count += generate_sidebyside_comparisons()

    if args.all:
        create_crs_summary_figure()

    if not (args.crs or args.compare or args.all):
        parser.print_help()
        return

    print(f"\n{'='*70}")
    print(f"VISUALIZATION COMPLETE")
    print(f"{'='*70}")
    print(f"Total figures generated: {total_count}")
    print(f"\nFigures saved to:")
    print(f"  - figures/crs_heatmaps/")
    print(f"  - figures/comparisons/")


if __name__ == '__main__':
    main()
