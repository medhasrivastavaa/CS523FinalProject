"""
Corruption Pair Screening Script

This script tests all pairs of corruptions at moderate severity to identify
which pairs have the strongest interaction effects (lowest CRS scores).

The goal is to select 2-3 corruption pairs for full compositional evaluation
based on which combinations show the most super-additive degradation.

Usage:
    python code/screen_pairs.py --model resnet18 --moderate_severity 0.5

Author: CS523 Fall 2025 Project Team
"""

import torch
import torch.nn as nn
import numpy as np
import argparse
import os
import json
from itertools import combinations
from tqdm import tqdm

# Import our custom modules
from corruptions import CORRUPTION_FUNCTIONS, apply_composed_corruption
from data_loader import get_cifar10_test_images_raw, CIFAR10_MEAN, CIFAR10_STD
from utils import save_results_json, calculate_crs
from models import get_cifar10_model

import torchvision.transforms as transforms


def load_pretrained_model(model_name='resnet18', device='cuda'):
    """
    Load a pretrained CIFAR-10 model.

    Args:
        model_name (str): Model architecture name
        device (str): 'cuda' or 'cpu'

    Returns:
        nn.Module: Loaded model in eval mode
    """
    print(f"Loading {model_name} model...")

    # Use our custom model loader
    model = get_cifar10_model(model_name, pretrained=True, device=device)
    model.eval()

    return model


def evaluate_single_corruption(model, images_and_labels, corruption_name,
                               severity, device='cuda'):
    """
    Evaluate model accuracy on images with a single corruption.

    Args:
        model (nn.Module): The model to evaluate
        images_and_labels (list): List of (PIL.Image, label) tuples
        corruption_name (str): Name of corruption
        severity (float): Corruption severity (0.0 to 1.0)
        device (str): Device to run on

    Returns:
        float: Top-1 accuracy
    """
    corruption_fn = CORRUPTION_FUNCTIONS[corruption_name]

    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    ])

    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for img, label in images_and_labels:
            # Apply corruption
            corrupted_img = corruption_fn(img, severity)

            # Convert to tensor and normalize
            img_tensor = normalize(corrupted_img).unsqueeze(0).to(device)
            label_tensor = torch.tensor([label]).to(device)

            # Forward pass
            outputs = model(img_tensor)
            _, predicted = outputs.max(1)

            total += 1
            correct += (predicted == label_tensor).sum().item()

    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def evaluate_composed_corruption(model, images_and_labels, corruption1_name,
                                 corruption2_name, severity1, severity2, device='cuda'):
    """
    Evaluate model accuracy on images with TWO corruptions applied sequentially.

    Args:
        model (nn.Module): The model to evaluate
        images_and_labels (list): List of (PIL.Image, label) tuples
        corruption1_name (str): First corruption
        corruption2_name (str): Second corruption
        severity1 (float): First corruption severity
        severity2 (float): Second corruption severity
        device (str): Device to run on

    Returns:
        float: Top-1 accuracy under composed corruption
    """
    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    ])

    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for img, label in images_and_labels:
            # Apply BOTH corruptions sequentially
            corrupted_img = apply_composed_corruption(
                img, corruption1_name, severity1, corruption2_name, severity2
            )

            # Convert to tensor and normalize
            img_tensor = normalize(corrupted_img).unsqueeze(0).to(device)
            label_tensor = torch.tensor([label]).to(device)

            # Forward pass
            outputs = model(img_tensor)
            _, predicted = outputs.max(1)

            total += 1
            correct += (predicted == label_tensor).sum().item()

    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def screen_corruption_pairs(model, images_and_labels, corruption_list,
                            moderate_severity, device='cuda'):
    """
    Test all pairs of corruptions at moderate severity and compute CRS scores.

    Args:
        model (nn.Module): Model to evaluate
        images_and_labels (list): Test data
        corruption_list (list): List of corruption names
        moderate_severity (float): Severity to test (e.g., 0.5)
        device (str): Device

    Returns:
        dict: Results for all pairs with CRS scores
    """
    print(f"\nScreening corruption pairs at severity {moderate_severity}...")

    # Step 1: Get single corruption accuracies (needed for CRS calculation)
    print("\nStep 1: Evaluating single corruptions...")
    single_accuracies = {}

    for corruption_name in corruption_list:
        print(f"  Testing {corruption_name}...")
        accuracy = evaluate_single_corruption(
            model, images_and_labels, corruption_name, moderate_severity, device
        )
        single_accuracies[corruption_name] = accuracy
        print(f"    Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # Step 2: Test all pairs
    print("\nStep 2: Evaluating corruption pairs...")
    pair_results = {}

    # Generate all pairs using combinations
    # e.g., (blur, noise), (blur, brightness), ...
    all_pairs = list(combinations(corruption_list, 2))
    print(f"  Total pairs to test: {len(all_pairs)}")

    for corruption1, corruption2 in all_pairs:
        pair_name = f"{corruption1}+{corruption2}"
        print(f"\n  Testing {pair_name}...")

        # Evaluate composed corruption
        pair_accuracy = evaluate_composed_corruption(
            model, images_and_labels, corruption1, corruption2,
            moderate_severity, moderate_severity, device
        )

        # Calculate CRS score
        # CRS = A_pair / (A_single1 * A_single2)
        crs = calculate_crs(
            pair_accuracy,
            single_accuracies[corruption1],
            single_accuracies[corruption2]
        )

        # Store results
        pair_results[pair_name] = {
            'corruption1': corruption1,
            'corruption2': corruption2,
            'severity': moderate_severity,
            'accuracy_pair': pair_accuracy,
            'accuracy_single1': single_accuracies[corruption1],
            'accuracy_single2': single_accuracies[corruption2],
            'CRS': crs
        }

        print(f"    Pair accuracy: {pair_accuracy:.4f} ({pair_accuracy*100:.2f}%)")
        print(f"    Single accuracies: {single_accuracies[corruption1]:.4f}, {single_accuracies[corruption2]:.4f}")
        print(f"    CRS score: {crs:.4f}")

        # Interpret CRS
        if crs < 0.7:
            print(f"    → STRONG interaction (super-additive degradation) ✓")
        elif crs < 0.85:
            print(f"    → Moderate interaction")
        else:
            print(f"    → Weak interaction (near-independent)")

    return {
        'single_corruptions': single_accuracies,
        'corruption_pairs': pair_results,
        'moderate_severity': moderate_severity
    }


def rank_pairs_by_interaction(pair_results):
    """
    Rank corruption pairs by interaction strength (CRS score).
    Lower CRS = stronger interaction.

    Args:
        pair_results (dict): Results from screen_corruption_pairs

    Returns:
        list: Sorted list of (pair_name, CRS) tuples
    """
    pairs_with_crs = [
        (pair_name, data['CRS'])
        for pair_name, data in pair_results['corruption_pairs'].items()
    ]

    # Sort by CRS (ascending - lower CRS = stronger interaction)
    sorted_pairs = sorted(pairs_with_crs, key=lambda x: x[1])

    return sorted_pairs


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Screen corruption pairs for interaction effects')
    parser.add_argument('--model', type=str, default='resnet18',
                       help='Model architecture (default: resnet18)')
    parser.add_argument('--moderate_severity', type=float, default=0.5,
                       help='Severity level to test pairs at (default: 0.5)')
    parser.add_argument('--num_test_images', type=int, default=1000,
                       help='Number of test images to use (default: 1000)')
    parser.add_argument('--output_dir', type=str, default='results/pair_screening',
                       help='Directory to save results')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--corruptions', nargs='+',
                       default=['blur', 'noise', 'brightness', 'contrast', 'saturation'],
                       help='Corruptions to test')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = load_pretrained_model(args.model, device)

    # Load test images
    print(f"\nLoading {args.num_test_images} test images...")
    images_and_labels = get_cifar10_test_images_raw(num_samples=args.num_test_images)
    print(f"Loaded {len(images_and_labels)} images")

    # Screen all corruption pairs
    results = screen_corruption_pairs(
        model, images_and_labels, args.corruptions,
        args.moderate_severity, device
    )

    # Rank pairs by interaction strength
    ranked_pairs = rank_pairs_by_interaction(results)

    # Add ranking to results
    results['ranked_pairs'] = ranked_pairs

    # Save results
    results_file = os.path.join(args.output_dir, 'pair_screening_results.json')
    save_results_json(results, results_file)

    # Print summary
    print("\n" + "="*70)
    print("PAIR SCREENING SUMMARY")
    print("="*70)
    print(f"Tested at moderate severity: {args.moderate_severity}")
    print(f"\nCorruption pairs ranked by interaction strength (lower CRS = stronger):")
    print("-"*70)
    print(f"{'Rank':<6} {'Pair':<30} {'CRS Score':<12} {'Pair Acc':<12} {'Interaction':<15}")
    print("-"*70)

    for rank, (pair_name, crs) in enumerate(ranked_pairs, 1):
        pair_data = results['corruption_pairs'][pair_name]
        pair_acc = pair_data['accuracy_pair']

        if crs < 0.7:
            interaction = "STRONG ✓"
        elif crs < 0.85:
            interaction = "Moderate"
        else:
            interaction = "Weak"

        print(f"{rank:<6} {pair_name:<30} {crs:<12.4f} {pair_acc:<12.4f} {interaction:<15}")

    print("-"*70)
    print("\nRECOMMENDATION:")
    print(f"Select top 2-3 pairs for full compositional evaluation:")
    for rank, (pair_name, crs) in enumerate(ranked_pairs[:3], 1):
        print(f"  {rank}. {pair_name} (CRS={crs:.4f})")

    print("\n" + "="*70)
    print(f"Results saved to: {results_file}")
    print("="*70)


if __name__ == "__main__":
    main()
