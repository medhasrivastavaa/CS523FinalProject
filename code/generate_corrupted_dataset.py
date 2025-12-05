"""
Compositional Corrupted Dataset Generator - Full Grid Analysis

This script generates CIFAR-10-C style corrupted test sets with COMPOSITIONAL corruptions
using a complete 9×9 severity grid for unbiased exploration of interaction surfaces.

Based on Phase 1 (severity exploration) and Phase 2 (pair screening) results with ImageNet-C
compliant corruptions, we generate datasets for 4 carefully selected corruption pairs.

Selected Pairs (from ImageNet-C screening):
1. blur+noise (11.1%) - Both destructive → catastrophic failure
2. noise+brightness (15.4%) - Destructive + beneficial → asymmetric dominance
3. blur+brightness (15.9%) - Destructive + beneficial → compensation test
4. brightness+saturation (85.4%) - Both beneficial → stable control

Grid Specification:
- Severity levels: [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0] (9 levels)
- 9×9 = 81 combinations per pair
- 4 pairs × 81 = 324 total datasets

Note: Uses ImageNet-C corruption parameters (Hendrycks & Dietterich, 2019)

Usage:
    python code/generate_corrupted_dataset.py --output_dir datasets/cifar10_compositional --num_images 10000

Author: CS523 Fall 2025 Project Team
"""

import torch
import numpy as np
import argparse
import os
import json
from tqdm import tqdm
from PIL import Image

# Import our custom modules
from corruptions import apply_composed_corruption
from data_loader import get_cifar10_test_images_raw

# CIFAR-10 class names for reference
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']


def get_corruption_pairs():
    """
    Define the 4 corruption pairs and their severity grids.

    Uses 9×9 uniform grid (0.0 to 1.0 in 0.125 increments) for unbiased
    exploration of compositional interaction surfaces.

    Returns:
        dict: Corruption pairs with severity combinations
    """
    # Generate 9×9 uniform grid: 81 combinations per pair
    severity_levels = np.linspace(0.0, 1.0, 9)
    severities_grid = []
    for sev1 in severity_levels:
        for sev2 in severity_levels:
            severities_grid.append((float(sev1), float(sev2)))

    print(f"Generated {len(severities_grid)} severity combinations (9×9 grid)")
    print(f"Severity levels: {[f'{s:.3f}' for s in severity_levels]}")

    pairs = {
        # Category 1: Most Degrading (Catastrophic Failure)
        'blur_noise': {
            'corruption1': 'blur',
            'corruption2': 'noise',
            'description': 'Both destructive - tests catastrophic compositional failure',
            'expected_accuracy': 0.111,  # From ImageNet-C screening at (0.5, 0.5)
            'severities': severities_grid  # 81 combinations
        },

        # Category 2: Destructive Dominates Beneficial (Asymmetric Interactions)
        'noise_brightness': {
            'corruption1': 'noise',
            'corruption2': 'brightness',
            'description': 'Destructive vs beneficial - tests if brightness can compensate for noise',
            'expected_accuracy': 0.154,  # From ImageNet-C screening at (0.5, 0.5)
            'severities': severities_grid  # 81 combinations
        },
        'blur_brightness': {
            'corruption1': 'blur',
            'corruption2': 'brightness',
            'description': 'Destructive vs beneficial - tests if brightness can rescue blur',
            'expected_accuracy': 0.159,  # From ImageNet-C screening at (0.5, 0.5)
            'severities': severities_grid  # 81 combinations
        },

        # Category 3: Both Beneficial (Stable Control)
        'brightness_saturation': {
            'corruption1': 'brightness',
            'corruption2': 'saturation',
            'description': 'Both beneficial - control group testing stable robustness',
            'expected_accuracy': 0.854,  # From ImageNet-C screening at (0.5, 0.5)
            'severities': severities_grid  # 81 combinations
        },
    }

    return pairs


def generate_corrupted_dataset(output_dir, num_images=10000, save_images=False):
    """
    Generate all compositional corrupted datasets.

    Args:
        output_dir (str): Base directory to save datasets
        num_images (int): Number of test images to corrupt (default: 10000 = full test set)
        save_images (bool): If True, save actual images (large!). If False, only generate on-the-fly.

    Returns:
        dict: Summary statistics
    """
    print("=" * 70)
    print("COMPOSITIONAL CORRUPTED DATASET GENERATION")
    print("=" * 70)

    # Create output directory structure
    os.makedirs(output_dir, exist_ok=True)

    # Load CIFAR-10 test set
    print(f"\nLoading {num_images} CIFAR-10 test images...")
    images_and_labels = get_cifar10_test_images_raw(num_samples=num_images)
    labels = [label for _, label in images_and_labels]

    print(f"Loaded {len(images_and_labels)} images")
    print(f"Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")

    # Get corruption pair definitions
    pairs = get_corruption_pairs()

    # Summary statistics
    summary = {
        'num_images': len(images_and_labels),
        'total_datasets': 0,
        'pairs': {}
    }

    # Generate datasets for each pair
    for pair_name, pair_config in pairs.items():
        print(f"\n{'=' * 70}")
        print(f"Generating datasets for: {pair_name}")
        print(f"Description: {pair_config['description']}")
        print(f"Expected accuracy: {pair_config['expected_accuracy']:.1%}")
        print(f"{'=' * 70}")

        corruption1 = pair_config['corruption1']
        corruption2 = pair_config['corruption2']

        pair_dir = os.path.join(output_dir, pair_name)
        os.makedirs(pair_dir, exist_ok=True)

        pair_summary = {
            'corruption1': corruption1,
            'corruption2': corruption2,
            'description': pair_config['description'],
            'expected_accuracy': pair_config['expected_accuracy'],
            'severity_combinations': []
        }

        # Generate for each severity combination
        for sev1, sev2 in pair_config['severities']:
            sev_name = f"sev_{sev1:.1f}_{sev2:.1f}".replace('.', 'p')
            sev_dir = os.path.join(pair_dir, sev_name)
            os.makedirs(sev_dir, exist_ok=True)

            print(f"\n  Generating {sev_name} (severity: {corruption1}={sev1}, {corruption2}={sev2})...")

            if save_images:
                # Save actual corrupted images (large file size!)
                images_dir = os.path.join(sev_dir, 'images')
                os.makedirs(images_dir, exist_ok=True)

                for idx, (img, label) in enumerate(tqdm(images_and_labels, desc=f"    {sev_name}")):
                    # Apply compositional corruption
                    corrupted_img = apply_composed_corruption(
                        img, corruption1, sev1, corruption2, sev2
                    )

                    # Save image
                    img_path = os.path.join(images_dir, f"{idx:05d}.png")
                    corrupted_img.save(img_path)

            else:
                # Just save metadata (images generated on-the-fly during evaluation)
                print(f"    Metadata saved (images will be generated on-the-fly)")

            # Save labels
            labels_path = os.path.join(sev_dir, 'labels.npy')
            np.save(labels_path, np.array(labels))

            # Save metadata for this severity combination
            metadata = {
                'pair_name': pair_name,
                'corruption1': corruption1,
                'corruption2': corruption2,
                'severity1': float(sev1),
                'severity2': float(sev2),
                'num_images': len(images_and_labels),
                'saved_images': save_images,
            }

            metadata_path = os.path.join(sev_dir, 'metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

            pair_summary['severity_combinations'].append({
                'severity1': float(sev1),
                'severity2': float(sev2),
                'directory': sev_dir,
                'num_images': len(images_and_labels)
            })

            summary['total_datasets'] += 1

            print(f"    ✓ Saved to {sev_dir}")

        summary['pairs'][pair_name] = pair_summary

    # Save overall summary
    summary_path = os.path.join(output_dir, 'dataset_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)
    print(f"Total datasets generated: {summary['total_datasets']}")
    print(f"Images per dataset: {summary['num_images']}")
    print(f"Total images: {summary['total_datasets'] * summary['num_images']:,}")
    print(f"\nSummary saved to: {summary_path}")
    print(f"Dataset root: {output_dir}")
    print("=" * 70)

    return summary


def verify_dataset(output_dir):
    """
    Verify the generated dataset by loading and checking a few samples.

    Args:
        output_dir (str): Dataset directory to verify
    """
    print("\n" + "=" * 70)
    print("DATASET VERIFICATION")
    print("=" * 70)

    summary_path = os.path.join(output_dir, 'dataset_summary.json')

    if not os.path.exists(summary_path):
        print(f"❌ Summary file not found: {summary_path}")
        return False

    with open(summary_path, 'r') as f:
        summary = json.load(f)

    print(f"\n✓ Found {summary['total_datasets']} datasets")
    print(f"✓ {summary['num_images']} images per dataset")

    # Check each pair
    all_valid = True
    for pair_name, pair_info in summary['pairs'].items():
        print(f"\n{pair_name}:")
        for sev_combo in pair_info['severity_combinations']:
            sev_dir = sev_combo['directory']

            # Check metadata
            metadata_path = os.path.join(sev_dir, 'metadata.json')
            labels_path = os.path.join(sev_dir, 'labels.npy')

            if os.path.exists(metadata_path) and os.path.exists(labels_path):
                labels = np.load(labels_path)
                print(f"  ✓ sev_{sev_combo['severity1']:.1f}_{sev_combo['severity2']:.1f}: "
                      f"{len(labels)} labels")
            else:
                print(f"  ❌ sev_{sev_combo['severity1']:.1f}_{sev_combo['severity2']:.1f}: "
                      f"Missing files!")
                all_valid = False

    if all_valid:
        print("\n" + "=" * 70)
        print("✓ DATASET VERIFICATION PASSED")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("❌ DATASET VERIFICATION FAILED - Some files missing")
        print("=" * 70)

    return all_valid


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Generate compositional corrupted CIFAR-10 test sets'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='datasets/cifar10_compositional',
        help='Output directory for corrupted datasets (default: datasets/cifar10_compositional)'
    )
    parser.add_argument(
        '--num_images',
        type=int,
        default=10000,
        help='Number of test images to use (default: 10000 = full test set)'
    )
    parser.add_argument(
        '--save_images',
        action='store_true',
        help='Save actual corrupted images (WARNING: large file size!). '
             'If not set, images generated on-the-fly during evaluation.'
    )
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Verify dataset after generation'
    )

    args = parser.parse_args()

    # Generate datasets
    summary = generate_corrupted_dataset(
        output_dir=args.output_dir,
        num_images=args.num_images,
        save_images=args.save_images
    )

    # Verify if requested
    if args.verify:
        verify_dataset(args.output_dir)

    # Print usage instructions
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("\nTo evaluate models on these datasets:")
    print(f"  python code/evaluate_models.py --dataset_dir {args.output_dir}")
    print("\nDataset structure:")
    print(f"  {args.output_dir}/")
    print("    ├── blur_noise/")
    print("    │   ├── sev_0p2_0p2/")
    print("    │   │   ├── metadata.json")
    print("    │   │   └── labels.npy")
    print("    │   ├── sev_0p3_0p3/")
    print("    │   └── ...")
    print("    ├── noise_saturation/")
    print("    ├── blur_brightness/")
    print("    ├── brightness_contrast/")
    print("    └── dataset_summary.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
