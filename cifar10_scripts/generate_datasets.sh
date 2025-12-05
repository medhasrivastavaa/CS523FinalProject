#!/bin/bash -l

# SCC Batch Script for Compositional Dataset Generation
# This generates all corrupted test sets for Phase 3

#$ -P cs523aw                        # Project name
#$ -l h_rt=2:00:00                   # Hard time limit: 2 hours (should be plenty)
#$ -N dataset_generation             # Job name
#$ -j y                              # Merge output and error files
#$ -m e                              # Email when job ends

# Enable error tracking
set -e  # Exit on any error
set -x  # Print commands as they execute (for debugging)

echo "========================================"
echo "Starting Dataset Generation Job"
echo "========================================"
echo "Job ID: $JOB_ID"
echo "Job Name: $JOB_NAME"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "Current directory: $(pwd)"
echo "========================================"

# Load required modules
echo "Loading modules..."
module load python3/3.10.12
echo "✓ Modules loaded"

# Activate virtual environment
echo "Activating virtual environment..."
source setup_exps/bin/activate
echo "✓ Virtual environment activated"

# Navigate to project directory
echo "Navigating to project directory..."
cd /projectnb/cs523aw/students/medhasr/setup_exps/CS523FinalProject/
echo "✓ Changed to directory: $(pwd)"

echo ""
echo "Python version:"
python --version

echo ""
echo "Note: Generating metadata only (images created on-the-fly during evaluation)"
echo ""

# Add code directory to Python path so imports work
echo "Adding code directory to PYTHONPATH..."
export PYTHONPATH="${PYTHONPATH}:./code"
echo "✓ PYTHONPATH updated"

echo "========================================"
echo "Running Dataset Generation"
echo "========================================"

# Generate compositional corrupted datasets
# Note: NOT using --save_images to save disk space
# Images will be generated on-the-fly during evaluation
python code/generate_corrupted_dataset.py \
    --output_dir datasets/cifar10_compositional \
    --num_images 10000 \
    --verify

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "Dataset Generation Completed Successfully!"
    echo "========================================"
    echo "Datasets saved to: datasets/cifar10_compositional/"
    echo ""
    echo "Generated 324 dataset configurations:"
    echo "  - 4 corruption pairs"
    echo "  - 81 severity combinations per pair (9×9 grid)"
    echo "  - 10,000 test images per configuration"
    echo ""
    echo "Total: 324 datasets ready for Phase 4 evaluation"
    echo ""
    echo "Job finished at: $(date)"
else
    echo ""
    echo "========================================"
    echo "ERROR: Dataset Generation Failed!"
    echo "========================================"
    echo "Check the error log for details"
    exit 1
fi
