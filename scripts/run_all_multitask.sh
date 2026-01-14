#!/bin/bash

# Run all multi-task experiments sequentially
# Usage: bash scripts/run_all_multitask.sh [gpu_id] [seed]
#   gpu_id: GPU to use (default: 0)
#   seed: random seed (default: 0)

set -e  # Exit on error

GPU_ID=${1:-0}
SEED=${2:-0}

echo "=============================================="
echo "Running all multi-task experiments"
echo "GPU: $GPU_ID, Seed: $SEED"
echo "=============================================="

# Load newer GCC for all models (required for GNN models' C++ JIT compilation,
# but also safe to use for sequence-based models)
module load gcc/10.3.0
export CC=gcc CXX=g++

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate torchdrug

# List of all multi-task configs
CONFIGS=(
    "classification_CNN.yaml"
    "classification_ResNet.yaml"
    "classification_LSTM.yaml"
    "classification_BERT.yaml"
    "classification_GCN.yaml"
    "classification_RGCN.yaml"
    "classification_GAT.yaml"
    "classification_GIN.yaml"
    "classification_CompGCN.yaml"
    "classification_MPNN.yaml"
)

CONFIG_DIR="./configs/multi_task"

for config in "${CONFIGS[@]}"; do
    echo ""
    echo "=============================================="
    echo "Running: $config"
    echo "=============================================="
    
    python scripts/run_single.py \
        --config "$CONFIG_DIR/$config" \
        --gpus "[$GPU_ID]" \
        --seed "$SEED"
    
    echo "Completed: $config"
done

echo ""
echo "=============================================="
echo "All multi-task experiments completed!"
echo "=============================================="

