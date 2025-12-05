#!/bin/bash -l

# SCC Batch Script for WideResNet-28-10 Evaluation
# Evaluates WideResNet-28-10 on all 324 compositional datasets

#$ -P cs523aw                        # Project name
#$ -l h_rt=30:00:00                   # Hard time limit: 30 hours
#$ -l gpus=1                          # Request 1 GPU
#$ -l gpu_c=7.0                       # GPU compute capability 7.0+
#$ -N eval_wideresnet                 # Job name
#$ -j y                              # Merge output and error files
#$ -m e                              # Email when job ends

# Enable error tracking
set -e  # Exit on any error
set -x  # Print commands as they execute (for debugging)

echo "========================================"
echo "Starting WideResNet-28-10 Evaluation"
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
module load cuda/11.8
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
echo "PyTorch version:"
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"

# Add code directory to Python path
echo "Adding code directory to PYTHONPATH..."
export PYTHONPATH="${PYTHONPATH}:./code"
echo "✓ PYTHONPATH updated"

echo "========================================"
echo "Running WideResNet-28-10 Evaluation"
echo "========================================"

# Run evaluation
python code/evaluate_models.py \
    --model wideresnet \
    --dataset_dir datasets/cifar10_compositional \
    --output_dir results/full_grid/wideresnet \
    --device cuda \
    --batch_size 256

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "WideResNet-28-10 Evaluation Completed Successfully!"
    echo "========================================"
    echo "Results saved to: results/full_grid/wideresnet/"
    echo ""
    echo "Job finished at: $(date)"
else
    echo ""
    echo "========================================"
    echo "ERROR: WideResNet-28-10 Evaluation Failed!"
    echo "========================================"
    echo "Check the error log for details"
    exit 1
fi
