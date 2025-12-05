"""
Severity Exploration Script

This script explores different corruption severities to identify:
1. Where accuracy starts to degrade
2. Where accuracy plateaus (no further meaningful change)
3. Optimal severity levels for final evaluation

This is the first step in the exploratory analysis phase.

Usage:
    python code/explore_severities.py --model resnet18 --num_severity_levels 20

Author: CS523 Fall 2025 Project Team
"""

import torch
import torch.nn as nn
import torchvision
import numpy as np
import argparse
import os
import json
from tqdm import tqdm

# Import our custom modules
from corruptions import CORRUPTION_FUNCTIONS
from data_loader import get_cifar10_test_images_raw, CIFAR10_MEAN, CIFAR10_STD
from utils import plot_degradation_curve, save_results_json, print_progress
from models import get_cifar10_model

import torchvision.transforms as transforms


def load_pretrained_model(model_name="resnet18", device="cuda"):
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


def evaluate_model_on_corrupted_data(
    model, images_and_labels, corruption_name, severity, device="cuda"
):
    """
    Evaluate model accuracy on corrupted images at a specific severity.

    Args:
        model (nn.Module): The model to evaluate
        images_and_labels (list): List of (PIL.Image, label) tuples
        corruption_name (str): Name of corruption to apply
        severity (float): Corruption severity (0.0 to 1.0)
        device (str): Device to run on

    Returns:
        float: Top-1 accuracy (0.0 to 1.0)
    """
    corruption_fn = CORRUPTION_FUNCTIONS[corruption_name]

    # Normalization transform
    normalize = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )

    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for img, label in images_and_labels:
            # Apply corruption
            corrupted_img = corruption_fn(img, severity)

            # Convert to tensor and normalize
            img_tensor = (
                normalize(corrupted_img).unsqueeze(0).to(device)
            )  # [1, 3, 32, 32]
            label_tensor = torch.tensor([label]).to(device)

            # Forward pass
            outputs = model(img_tensor)
            _, predicted = outputs.max(1)

            total += 1
            correct += (predicted == label_tensor).sum().item()

    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def explore_corruption_severities(
    model, images_and_labels, corruption_name, severity_levels, device="cuda"
):
    """
    Test a corruption across multiple severity levels.

    Args:
        model (nn.Module): Model to evaluate
        images_and_labels (list): Test data
        corruption_name (str): Corruption to test
        severity_levels (list): List of severities to test
        device (str): Device

    Returns:
        dict: Results containing severities and accuracies
    """
    print(f"\nExploring {corruption_name} corruption...")

    accuracies = []

    for idx, severity in enumerate(severity_levels):
        # Evaluate at this severity
        accuracy = evaluate_model_on_corrupted_data(
            model, images_and_labels, corruption_name, severity, device
        )
        accuracies.append(accuracy)

        # Print progress
        print(
            f"  Severity {severity:.2f}: Accuracy = {accuracy:.4f} ({accuracy*100:.2f}%)"
        )

    results = {
        "corruption": corruption_name,
        "severities": severity_levels,
        "accuracies": accuracies,
    }

    return results


def find_plateau_point(severities, accuracies, threshold=0.4):
    """
    Find the severity where accuracy drops below threshold and plateaus.

    Args:
        severities (list): List of severity values
        accuracies (list): Corresponding accuracy values
        threshold (float): Accuracy threshold (default 0.4 = 40%)

    Returns:
        dict: Plateau analysis results
    """
    # Find first point where accuracy < threshold
    plateau_idx = None
    for idx, acc in enumerate(accuracies):
        if acc < threshold:
            plateau_idx = idx
            break

    if plateau_idx is not None:
        plateau_severity = severities[plateau_idx]
    else:
        plateau_severity = None

    # Find where accuracy change becomes small (< 2% between consecutive points)
    small_change_idx = None
    for idx in range(1, len(accuracies)):
        change = abs(accuracies[idx] - accuracies[idx - 1])
        if change < 0.02 and accuracies[idx] < threshold:
            small_change_idx = idx
            break

    analysis = {
        "plateau_severity": plateau_severity,
        "plateau_accuracy": accuracies[plateau_idx] if plateau_idx else None,
        "small_change_severity": (
            severities[small_change_idx] if small_change_idx else None
        ),
        "threshold": threshold,
    }

    return analysis


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Explore corruption severity levels")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        help="Model architecture (default: resnet18)",
    )
    parser.add_argument(
        "--num_severity_levels",
        type=int,
        default=20,
        help="Number of severity levels to test (default: 20)",
    )
    parser.add_argument(
        "--num_test_images",
        type=int,
        default=1000,
        help="Number of test images to use (default: 1000, max: 10000)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/exploration",
        help="Directory to save results",
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to use (cuda or cpu)"
    )
    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=["blur", "noise", "brightness", "contrast", "saturation"],
        help="Corruptions to test",
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = load_pretrained_model(args.model, device)

    # Load test images (subset for faster exploration)
    print(f"\nLoading {args.num_test_images} test images...")
    images_and_labels = get_cifar10_test_images_raw(num_samples=args.num_test_images)
    print(f"Loaded {len(images_and_labels)} images")

    # Define severity levels to test
    severity_levels = np.linspace(0.0, 1.0, args.num_severity_levels).tolist()
    print(
        f"\nTesting {len(severity_levels)} severity levels: {[f'{s:.2f}' for s in severity_levels[:5]]}..."
    )

    # Explore each corruption
    all_results = {}

    for corruption_name in args.corruptions:
        if corruption_name not in CORRUPTION_FUNCTIONS:
            print(f"Warning: Unknown corruption '{corruption_name}', skipping")
            continue

        # Test this corruption across all severities
        results = explore_corruption_severities(
            model, images_and_labels, corruption_name, severity_levels, device
        )

        # Analyze plateau point
        plateau_analysis = find_plateau_point(
            results["severities"], results["accuracies"], threshold=0.4
        )

        # Add plateau analysis to results
        results["plateau_analysis"] = plateau_analysis

        # Save results
        all_results[corruption_name] = results

        # Save individual corruption results
        result_file = os.path.join(args.output_dir, f"{corruption_name}_results.json")
        save_results_json(results, result_file)

        # Plot degradation curve
        plot_file = os.path.join(
            args.output_dir, "plots", f"{corruption_name}_degradation.png"
        )
        plot_degradation_curve(
            results["severities"],
            results["accuracies"],
            corruption_name.capitalize(),
            args.model,
            save_path=plot_file,
        )

        # Print plateau analysis
        print(f"\n  Plateau analysis for {corruption_name}:")
        if (
            plateau_analysis["plateau_severity"] is not None
            and plateau_analysis["plateau_accuracy"] is not None
        ):
            print(
                f"    Drops below 40% at severity: {plateau_analysis['plateau_severity']:.2f}"
            )
            print(
                f"    Accuracy at plateau: {plateau_analysis['plateau_accuracy']:.4f}"
            )
        else:
            print(
                f"    Never drops below 40% threshold (model too robust or threshold too low)"
            )

    # Save combined results
    combined_file = os.path.join(args.output_dir, "all_corruptions_summary.json")
    save_results_json(all_results, combined_file)

    # Print summary
    print("\n" + "=" * 60)
    print("EXPLORATION SUMMARY")
    print("=" * 60)
    for corruption_name, results in all_results.items():
        clean_acc = results["accuracies"][0]  # Severity 0.0
        worst_acc = min(results["accuracies"])
        print(f"\n{corruption_name.capitalize()}:")
        print(f"  Clean accuracy: {clean_acc:.4f} ({clean_acc*100:.2f}%)")
        print(f"  Worst accuracy: {worst_acc:.4f} ({worst_acc*100:.2f}%)")
        print(f"  Degradation: {(clean_acc - worst_acc)*100:.2f}%")

        plateau = results["plateau_analysis"]
        if plateau["plateau_severity"] is not None:
            print(f"  Plateaus at severity: {plateau['plateau_severity']:.2f}")

    print("\n" + "=" * 60)
    print(f"All results saved to: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
