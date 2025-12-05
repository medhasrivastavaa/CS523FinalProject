"""
Model Evaluation on Compositional Corrupted Datasets

This script evaluates a single model on all 324 compositional corrupted datasets.
It generates corrupted images on-the-fly and computes accuracy for each
severity combination.

Usage:
    python code/evaluate_models.py \
        --model resnet20 \
        --dataset_dir datasets/cifar10_compositional \
        --output_dir results/full_grid/resnet20 \
        --device cuda \
        --batch_size 256

Author: CS523 Fall 2025 Project Team
"""

import torch
import torch.nn as nn
import numpy as np
import json
import argparse
import os
from pathlib import Path
from tqdm import tqdm
import time

# Import project modules
from models import get_cifar10_model
from data_loader import get_cifar10_test_images_raw
from corruptions import apply_composed_corruption


def load_dataset_metadata(dataset_path):
    """
    Load metadata and labels for a dataset.

    Args:
        dataset_path (str): Path to dataset directory

    Returns:
        tuple: (metadata dict, labels array)
    """
    metadata_path = os.path.join(dataset_path, 'metadata.json')
    labels_path = os.path.join(dataset_path, 'labels.npy')

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    labels = np.load(labels_path)

    return metadata, labels


def generate_corrupted_images(images_and_labels, corruption1, severity1, corruption2, severity2):
    """
    Generate corrupted images on-the-fly.

    Args:
        images_and_labels (list): List of (PIL.Image, label) tuples
        corruption1 (str): First corruption name
        severity1 (float): First corruption severity
        corruption2 (str): Second corruption severity
        severity2 (float): Second corruption severity

    Returns:
        list: List of corrupted PIL Images
    """
    corrupted_images = []
    for img, _ in images_and_labels:
        corrupted = apply_composed_corruption(img, corruption1, severity1, corruption2, severity2)
        corrupted_images.append(corrupted)

    return corrupted_images


def pil_images_to_tensor_batch(pil_images, device='cuda'):
    """
    Convert list of PIL Images to PyTorch tensor batch with CIFAR-10 normalization.

    IMPORTANT: pytorch-cifar-models (chenyaofo) are trained with CIFAR-10 normalization:
        mean = [0.4914, 0.4822, 0.4465]
        std  = [0.2470, 0.2435, 0.2616]

    Args:
        pil_images (list): List of PIL Images (32x32 RGB)
        device (str): Device to load tensors on

    Returns:
        torch.Tensor: Batch tensor of shape (N, 3, 32, 32) with CIFAR-10 normalization
    """
    # CIFAR-10 normalization constants (standard for pytorch-cifar-models)
    cifar10_mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    cifar10_std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)

    # Convert PIL to numpy arrays and normalize to [0, 1]
    np_images = [np.array(img, dtype=np.float32) / 255.0 for img in pil_images]

    # Stack into single array: (N, 32, 32, 3)
    batch = np.stack(np_images, axis=0)

    # Apply CIFAR-10 normalization: (x - mean) / std
    # Broadcasting: mean and std have shape (3,), batch has shape (N, 32, 32, 3)
    batch = (batch - cifar10_mean) / cifar10_std

    # Transpose to PyTorch format: (N, 3, 32, 32)
    batch = np.transpose(batch, (0, 3, 1, 2))

    # Convert to tensor
    tensor_batch = torch.from_numpy(batch).to(device)

    return tensor_batch


def evaluate_on_corrupted_dataset(model, images_and_labels, metadata, device='cuda', batch_size=256):
    """
    Evaluate model on a single corrupted dataset.

    Args:
        model (nn.Module): Model to evaluate
        images_and_labels (list): List of (PIL.Image, label) clean images
        metadata (dict): Dataset metadata with corruption info
        device (str): Device for inference
        batch_size (int): Batch size for inference

    Returns:
        dict: Results dictionary with accuracy and metadata
    """
    model.eval()

    corruption1 = metadata['corruption1']
    corruption2 = metadata['corruption2']
    severity1 = metadata['severity1']
    severity2 = metadata['severity2']

    # Generate corrupted images on-the-fly
    corrupted_images = generate_corrupted_images(
        images_and_labels,
        corruption1,
        severity1,
        corruption2,
        severity2
    )

    # Extract labels
    labels = np.array([label for _, label in images_and_labels])

    # Run inference in batches
    all_predictions = []

    with torch.no_grad():
        for i in range(0, len(corrupted_images), batch_size):
            batch_images = corrupted_images[i:i+batch_size]

            # Convert to tensor
            batch_tensor = pil_images_to_tensor_batch(batch_images, device=device)

            # Forward pass
            outputs = model(batch_tensor)

            # Get predictions
            _, preds = torch.max(outputs, 1)
            all_predictions.extend(preds.cpu().numpy())

    all_predictions = np.array(all_predictions)

    # Compute accuracy
    accuracy = np.mean(all_predictions == labels)

    # Create result dictionary
    result = {
        'pair_name': metadata['pair_name'],
        'corruption1': corruption1,
        'corruption2': corruption2,
        'severity1': severity1,
        'severity2': severity2,
        'num_images': len(images_and_labels),
        'accuracy': float(accuracy),
        'correct': int(np.sum(all_predictions == labels)),
        'total': len(labels)
    }

    return result


def evaluate_model_on_all_datasets(model_name, dataset_dir, output_dir, device='cuda', batch_size=256):
    """
    Evaluate a model on all 324 compositional datasets.

    Args:
        model_name (str): Model name ('resnet20', 'wideresnet', 'vgg16')
        dataset_dir (str): Root directory containing all datasets
        output_dir (str): Directory to save results
        device (str): Device for inference
        batch_size (int): Batch size for inference

    Returns:
        dict: All results
    """
    print("=" * 70)
    print(f"EVALUATING {model_name.upper()} ON COMPOSITIONAL DATASETS")
    print("=" * 70)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print(f"\nLoading {model_name} model...")
    model = get_cifar10_model(model_name, pretrained=True, device=device)
    model.eval()
    print(f"✓ Model loaded on {device}")

    # Load CIFAR-10 test images once (reuse for all datasets)
    print(f"\nLoading CIFAR-10 test images...")
    images_and_labels = get_cifar10_test_images_raw(num_samples=10000)
    print(f"✓ Loaded {len(images_and_labels)} images")

    # Find all dataset directories
    all_results = []
    pair_dirs = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d)) and not d.startswith('.')])

    print(f"\nFound {len(pair_dirs)} corruption pairs")
    print(f"Pairs: {pair_dirs}")

    total_datasets = 0
    for pair_dir in pair_dirs:
        pair_path = os.path.join(dataset_dir, pair_dir)
        severity_dirs = sorted([d for d in os.listdir(pair_path) if os.path.isdir(os.path.join(pair_path, d)) and d.startswith('sev_')])
        total_datasets += len(severity_dirs)

    print(f"\nTotal datasets to evaluate: {total_datasets}")
    print(f"Expected runtime: ~{total_datasets * 5 / 60:.1f} minutes ({total_datasets * 5 / 3600:.1f} hours)")
    print()

    # Evaluate each dataset
    start_time = time.time()
    dataset_count = 0

    for pair_dir in pair_dirs:
        pair_path = os.path.join(dataset_dir, pair_dir)
        severity_dirs = sorted([d for d in os.listdir(pair_path) if os.path.isdir(os.path.join(pair_path, d)) and d.startswith('sev_')])

        print(f"\n{'='*70}")
        print(f"Evaluating pair: {pair_dir} ({len(severity_dirs)} severity combinations)")
        print(f"{'='*70}")

        pair_results = []

        for severity_dir in tqdm(severity_dirs, desc=f"  {pair_dir}"):
            dataset_path = os.path.join(pair_path, severity_dir)

            # Load metadata and labels
            metadata, labels = load_dataset_metadata(dataset_path)

            # Evaluate
            result = evaluate_on_corrupted_dataset(
                model,
                images_and_labels,
                metadata,
                device=device,
                batch_size=batch_size
            )

            pair_results.append(result)
            all_results.append(result)

            dataset_count += 1

            # Periodic saving (every 10 datasets)
            if dataset_count % 10 == 0:
                # Save intermediate results
                intermediate_path = os.path.join(output_dir, f'results_partial_{dataset_count}.json')
                with open(intermediate_path, 'w') as f:
                    json.dump(all_results, f, indent=2)

                # Print progress
                elapsed = time.time() - start_time
                avg_time = elapsed / dataset_count
                remaining = (total_datasets - dataset_count) * avg_time
                print(f"\n  Progress: {dataset_count}/{total_datasets} ({dataset_count/total_datasets*100:.1f}%)")
                print(f"  Elapsed: {elapsed/3600:.2f}h, Remaining: {remaining/3600:.2f}h")

        # Save pair results
        pair_output_path = os.path.join(output_dir, f'{pair_dir}_results.json')
        with open(pair_output_path, 'w') as f:
            json.dump(pair_results, f, indent=2)

        print(f"\n  ✓ Saved {pair_dir} results to {pair_output_path}")

    # Save final results
    final_output_path = os.path.join(output_dir, 'all_results.json')
    with open(final_output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Create summary statistics
    summary = {
        'model_name': model_name,
        'total_datasets': len(all_results),
        'num_images_per_dataset': 10000,
        'device': device,
        'batch_size': batch_size,
        'total_runtime_seconds': time.time() - start_time,
        'average_accuracy': float(np.mean([r['accuracy'] for r in all_results])),
        'min_accuracy': float(np.min([r['accuracy'] for r in all_results])),
        'max_accuracy': float(np.max([r['accuracy'] for r in all_results])),
    }

    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"Model: {model_name}")
    print(f"Total datasets: {len(all_results)}")
    print(f"Average accuracy: {summary['average_accuracy']:.4f} ({summary['average_accuracy']*100:.2f}%)")
    print(f"Min accuracy: {summary['min_accuracy']:.4f} ({summary['min_accuracy']*100:.2f}%)")
    print(f"Max accuracy: {summary['max_accuracy']:.4f} ({summary['max_accuracy']*100:.2f}%)")
    print(f"Total runtime: {summary['total_runtime_seconds']/3600:.2f} hours")
    print(f"\nResults saved to:")
    print(f"  - {final_output_path}")
    print(f"  - {summary_path}")
    print("=" * 70)

    return all_results, summary


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Evaluate a model on compositional corrupted datasets'
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['resnet20', 'mobilenetv2', 'vgg16'],
        help='Model to evaluate'
    )
    parser.add_argument(
        '--dataset_dir',
        type=str,
        default='datasets/cifar10_compositional',
        help='Root directory containing corrupted datasets'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save results'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (cuda or cpu)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=256,
        help='Batch size for inference (default: 256)'
    )

    args = parser.parse_args()

    # Set device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠ CUDA not available, falling back to CPU")
        args.device = 'cpu'

    print(f"Using device: {args.device}")
    if args.device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Run evaluation
    results, summary = evaluate_model_on_all_datasets(
        model_name=args.model,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size
    )

    print("\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()
