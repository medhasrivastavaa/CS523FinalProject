#!/bin/bash -l

# SCC Batch Script for Severity Exploration
# This script runs the severity exploration on SCC with GPU support

#$ -P cs523aw                          # Project name (replace with your actual project)
#$ -l h_rt=6:00:00                   # Hard time limit: 6 hours
#$ -N severity_exploration           # Job name
#$ -j y                              # Merge output and error files
#$ -m e                              # Email when job ends
#$ -l gpus=1                         # Request 1 GPU
#$ -l gpu_c=7.0                      # Minimum GPU compute capability

# Enable error tracking
set -e  # Exit on any error
set -x  # Print commands as they execute (for debugging)

# The above lines are SGE directives that tell the scheduler:
# - Which project to charge compute time to
# - Maximum runtime (6 hours)
# - Job name (appears in qstat)
# - Merge stdout and stderr into one file
# - Send email when job finishes
# - Request 1 GPU with compute capability >= 7.0 (for modern GPUs)

echo "========================================"
echo "Starting Severity Exploration Job"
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
python -c "import torch; print(torch.__version__)"

echo ""
echo "CUDA available:"
python -c "import torch; print(torch.cuda.is_available())"

echo ""
echo "Note: Model weights will be downloaded automatically on first run"
echo ""

# Add code directory to Python path so imports work
echo "Adding code directory to PYTHONPATH..."
export PYTHONPATH="${PYTHONPATH}:./code"
echo "✓ PYTHONPATH updated"

echo "========================================"
echo "Running Severity Exploration"
echo "========================================"

# Run the exploration script
python code/explore_severities.py \
    --model resnet18 \
    --num_severity_levels 20 \
    --num_test_images 1000 \
    --output_dir results/exploration \
    --device cuda \
    --corruptions blur noise brightness contrast saturation

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "Severity Exploration Completed Successfully!"
    echo "========================================"
    echo "Results saved to: results/exploration/"
    echo "Job finished at: $(date)"
else
    echo ""
    echo "========================================"
    echo "ERROR: Severity Exploration Failed!"
    echo "========================================"
    echo "Check the error log for details"
    exit 1
fi
