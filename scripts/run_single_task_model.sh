#!/bin/bash

# Run all single-task experiments for a specific model
# Usage: bash scripts/run_single_task_model.sh <model_name> [gpu_id] [seed]
#   model_name: CNN, ResNet, LSTM, BERT, GCN, RGCN, GAT, GIN, CompGCN, MPNN
#   gpu_id: GPU to use (default: 0)
#   seed: random seed (default: 0)

set -e  # Exit on error

# Check if model name is provided
if [ -z "$1" ]; then
    echo "Error: Model name is required"
    echo "Usage: bash scripts/run_single_task_model.sh <model_name> [gpu_id] [seed]"
    echo "Available models: CNN, ResNet, LSTM, BERT, GCN, RGCN, GAT, GIN, CompGCN, MPNN"
    exit 1
fi

MODEL=$1
GPU_ID=${2:-0}
SEED=${3:-0}

CONFIG_DIR="./configs/single_task/$MODEL"

# Check if model directory exists
if [ ! -d "$CONFIG_DIR" ]; then
    echo "Error: Model directory not found: $CONFIG_DIR"
    echo "Available models: CNN, ResNet, LSTM, BERT, GCN, RGCN, GAT, GIN, CompGCN, MPNN"
    exit 1
fi

echo "=============================================="
echo "Running all single-task experiments for: $MODEL"
echo "GPU: $GPU_ID, Seed: $SEED"
echo "=============================================="

# Load newer GCC for all models (required for GNN models' C++ JIT compilation,
# but also safe to use for sequence-based models)
module load gcc/10.3.0
export CC=gcc CXX=g++

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate torchdrug

# Explicit list of tasks (comment out completed ones)
# Tasks run in this order, interaction runs last with 4 GPUs
TASKS=(
    "class"
    "domain"
    "family"
    "genus"
    "immunogenicity"
    "inferred_origin"
    "kingdom"
    "link"
    "order"
    "phylum"
    "species"
)

# Run each task
for task in "${TASKS[@]}"; do
    config="${CONFIG_DIR}/${task}_${MODEL}.yaml"
    
    # Skip if config doesn't exist
    if [ ! -f "$config" ]; then
        echo "Warning: Config not found, skipping: $config"
        continue
    fi
    
    echo ""
    echo "=============================================="
    echo "Running: ${task}_${MODEL}.yaml"
    echo "=============================================="
    
    python scripts/run_single.py \
        --config "$config" \
        --gpus "[$GPU_ID]" \
        --seed "$SEED"
    
    echo "Completed: ${task}_${MODEL}.yaml"
done

# Run interaction task last with 4 GPUs (uses ESM protein encoder which is memory-heavy)
# Uses torchrun for distributed training across multiple GPUs
INTERACTION_CONFIG="${CONFIG_DIR}/interaction_${MODEL}.yaml"
if [ -f "$INTERACTION_CONFIG" ]; then
    echo ""
    echo "=============================================="
    echo "Running: interaction_${MODEL}.yaml (with 4 GPUs - distributed training)"
    echo "=============================================="
    
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
        scripts/run_single.py \
        --config "$INTERACTION_CONFIG" \
        --gpus "[0,1,2,3]" \
        --seed "$SEED"
    
    echo "Completed: interaction_${MODEL}.yaml"
fi

echo ""
echo "=============================================="
echo "All single-task experiments for $MODEL completed!"
echo "=============================================="

