import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
import os
import json


def visualize_corruptions(original_image, corruptions_dict, save_path=None):
    """
    Visualize original image alongside various corruptions.

    Args:
        original_image (PIL.Image): Original clean image
        corruptions_dict (dict): Dictionary mapping corruption names to corrupted images
            Example: {'blur_0.5': blurred_img, 'noise_0.3': noisy_img}
        save_path (str, optional): Path to save figure (None = display only)

    Example:
        >>> from corruptions import apply_gaussian_blur, apply_gaussian_noise
        >>> original = Image.open('test.png')
        >>> corruptions = {
        >>>     'Blur 0.3': apply_gaussian_blur(original, 0.3),
        >>>     'Blur 0.7': apply_gaussian_blur(original, 0.7),
        >>>     'Noise 0.5': apply_gaussian_noise(original, 0.5),
        >>> }
        >>> visualize_corruptions(original, corruptions, 'corruptions.png')
    """
    num_corruptions = len(corruptions_dict)
    num_cols = min(4, num_corruptions + 1)  # Max 4 columns
    num_rows = (num_corruptions + 1 + num_cols - 1) // num_cols  # Ceiling division

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 3, num_rows * 3))

    # Flatten axes for easy indexing
    if num_rows == 1 and num_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten() if num_rows > 1 or num_cols > 1 else [axes]

    # Plot original image
    axes[0].imshow(original_image)
    axes[0].set_title("Original", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    # Plot corrupted images
    for idx, (name, corrupted_img) in enumerate(corruptions_dict.items(), start=1):
        axes[idx].imshow(corrupted_img)
        axes[idx].set_title(name, fontsize=10)
        axes[idx].axis("off")

    # Hide any unused subplots
    for idx in range(len(corruptions_dict) + 1, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_degradation_curve(
    severities, accuracies, corruption_name, model_name, save_path=None
):
    """
    Plot accuracy degradation curve as a function of corruption severity.

    Args:
        severities (list): List of severity values (e.g., [0.0, 0.1, ..., 1.0])
        accuracies (list): Corresponding accuracy values
        corruption_name (str): Name of corruption type
        model_name (str): Name of model
        save_path (str, optional): Path to save plot

    Example:
        >>> severities = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        >>> accuracies = [0.95, 0.89, 0.75, 0.58, 0.42, 0.35]
        >>> plot_degradation_curve(severities, accuracies, 'Blur', 'ResNet-18')
    """
    plt.figure(figsize=(8, 6))

    plt.plot(
        severities, accuracies, marker="o", linewidth=2, markersize=8, label=model_name
    )

    # Add horizontal line at 40% accuracy (typical threshold)
    plt.axhline(y=0.4, color="red", linestyle="--", alpha=0.5, label="40% threshold")

    plt.xlabel("Corruption Severity", fontsize=12)
    plt.ylabel("Top-1 Accuracy", fontsize=12)
    plt.title(
        f"Accuracy Degradation: {model_name} on {corruption_name}",
        fontsize=14,
        fontweight="bold",
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim([0, 1.0])
    plt.xlim([min(severities), max(severities)])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved degradation curve to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_heatmap(
    severity_grid,
    accuracy_matrix,
    corruption1_name,
    corruption2_name,
    model_name,
    save_path=None,
):
    """
    Plot accuracy heatmap for composed corruptions.

    Args:
        severity_grid (list): List of severity levels (e.g., [0.0, 0.2, 0.4, 0.6, 0.8])
        accuracy_matrix (numpy.ndarray): 2D array of accuracies, shape [len(grid), len(grid)]
        corruption1_name (str): Name of first corruption (x-axis)
        corruption2_name (str): Name of second corruption (y-axis)
        model_name (str): Model name
        save_path (str, optional): Path to save plot

    Example:
        >>> severities = [0.0, 0.2, 0.4, 0.6, 0.8]
        >>> # accuracy_matrix[i, j] = accuracy at blur=severities[i], brightness=severities[j]
        >>> acc_matrix = np.random.rand(5, 5) * 0.5 + 0.4  # Dummy data
        >>> plot_heatmap(severities, acc_matrix, 'Blur', 'Brightness', 'ResNet-18')
    """
    plt.figure(figsize=(10, 8))

    # Create heatmap
    im = plt.imshow(accuracy_matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1.0)

    # Set ticks and labels
    plt.xticks(range(len(severity_grid)), [f"{s:.1f}" for s in severity_grid])
    plt.yticks(range(len(severity_grid)), [f"{s:.1f}" for s in severity_grid])

    plt.xlabel(f"{corruption1_name} Severity", fontsize=12)
    plt.ylabel(f"{corruption2_name} Severity", fontsize=12)
    plt.title(
        f"Accuracy Heatmap: {model_name}\n{corruption1_name} + {corruption2_name}",
        fontsize=14,
        fontweight="bold",
    )

    # Add colorbar
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label("Top-1 Accuracy", fontsize=11)

    # Add text annotations showing accuracy values
    for i in range(len(severity_grid)):
        for j in range(len(severity_grid)):
            text = plt.text(
                j,
                i,
                f"{accuracy_matrix[i, j]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved heatmap to {save_path}")
    else:
        plt.show()

    plt.close()


def save_results_json(results_dict, save_path):
    """
    Save results dictionary to JSON file.

    Args:
        results_dict (dict): Results to save
        save_path (str): Path to JSON file

    Example:
        >>> results = {
        >>>     'model': 'resnet18',
        >>>     'corruption': 'blur',
        >>>     'severities': [0.0, 0.2, 0.4],
        >>>     'accuracies': [0.95, 0.87, 0.72]
        >>> }
        >>> save_results_json(results, 'results/blur_results.json')
    """

    # Convert numpy arrays to lists for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return obj

    serializable_dict = {k: convert_to_serializable(v) for k, v in results_dict.items()}

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save to JSON
    with open(save_path, "w") as f:
        json.dump(serializable_dict, f, indent=2)

    print(f"Saved results to {save_path}")


def load_results_json(load_path):
    """
    Load results from JSON file.

    Args:
        load_path (str): Path to JSON file

    Returns:
        dict: Loaded results dictionary
    """
    with open(load_path, "r") as f:
        results = json.load(f)

    print(f"Loaded results from {load_path}")
    return results


def create_example_grid(
    images_and_labels, class_names, num_examples=10, save_path=None
):
    """
    Create a grid showing example images from CIFAR-10.

    Args:
        images_and_labels (list): List of (PIL.Image, label) tuples
        class_names (list): List of class names
        num_examples (int): Number of examples to show
        save_path (str, optional): Path to save figure

    Example:
        >>> from data_loader import get_cifar10_test_images_raw, get_class_names
        >>> images = get_cifar10_test_images_raw(num_samples=100)
        >>> create_example_grid(images, get_class_names(), num_examples=20)
    """
    num_examples = min(num_examples, len(images_and_labels))
    num_cols = 5
    num_rows = (num_examples + num_cols - 1) // num_cols

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 2, num_rows * 2))
    axes = axes.flatten() if num_rows > 1 else [axes]

    for idx in range(num_examples):
        image, label = images_and_labels[idx]
        axes[idx].imshow(image)
        axes[idx].set_title(f"{class_names[label]}", fontsize=9)
        axes[idx].axis("off")

    # Hide unused subplots
    for idx in range(num_examples, len(axes)):
        axes[idx].axis("off")

    plt.suptitle("CIFAR-10 Test Examples", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved example grid to {save_path}")
    else:
        plt.show()

    plt.close()


def calculate_crs(accuracy_pair, accuracy_single1, accuracy_single2):
    """
    Calculate Compositional Robustness Score (CRS).

    CRS = Apair(s1, s2) / (Aindiv(s1) * Aindiv(s2))

    Args:
        accuracy_pair (float): Accuracy under composed corruption
        accuracy_single1 (float): Accuracy under first corruption alone
        accuracy_single2 (float): Accuracy under second corruption alone

    Returns:
        float: CRS score
            - < 1.0: Corruptions amplify each other (super-additive degradation)
            - ≈ 1.0: Independent effects
            - > 1.0: Model more robust than expected

    Example:
        >>> crs = calculate_crs(0.50, 0.75, 0.80)
        >>> print(f"CRS: {crs:.3f}")  # CRS: 0.833 (super-additive degradation)
    """
    if accuracy_single1 == 0 or accuracy_single2 == 0:
        return 0.0  # Avoid division by zero

    crs = accuracy_pair / (accuracy_single1 * accuracy_single2)
    return crs


def print_progress(current, total, prefix="", suffix="", bar_length=50):
    """
    Print a progress bar to terminal.

    Args:
        current (int): Current iteration
        total (int): Total iterations
        prefix (str): Text before progress bar
        suffix (str): Text after progress bar
        bar_length (int): Length of progress bar

    Example:
        >>> for i in range(100):
        >>>     print_progress(i + 1, 100, prefix='Processing:', suffix='Complete')
    """
    filled_length = int(bar_length * current // total)
    bar = "█" * filled_length + "-" * (bar_length - filled_length)
    percent = 100.0 * current / total

    print(f"\r{prefix} |{bar}| {percent:.1f}% {suffix}", end="", flush=True)

    if current == total:
        print()  # New line when complete


if __name__ == "__main__":
    """
    Test utility functions.
    """
    print("Utility functions module loaded successfully!")
    print("\nAvailable functions:")
    print("  - visualize_corruptions(): Show original + corrupted images")
    print("  - plot_degradation_curve(): Plot accuracy vs severity")
    print("  - plot_heatmap(): Visualize composed corruption results")
    print("  - save_results_json(): Save results to JSON")
    print("  - calculate_crs(): Compute Compositional Robustness Score")

    # Test CRS calculation
    print("\nExample CRS calculation:")
    crs = calculate_crs(0.50, 0.75, 0.80)
    print(f"  Accuracy (blur+bright): 50%")
    print(f"  Accuracy (blur only): 75%")
    print(f"  Accuracy (bright only): 80%")
    print(f"  CRS = 0.50 / (0.75 * 0.80) = {crs:.3f}")
    if crs < 1.0:
        print(f"  → Super-additive degradation (corruptions amplify each other)")
