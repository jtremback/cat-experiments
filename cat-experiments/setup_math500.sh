#!/bin/bash
#
# MATH-500 Evaluation - Simple Setup Script
# No OpenAI API needed. Just PyTorch + HuggingFace.
#
# Usage:
#   ./setup_math500.sh install       # Install dependencies
#   ./setup_math500.sh run           # Run evaluation
#   ./setup_math500.sh test          # Quick test (10 samples)
#

set -e

ENV_NAME="cat-math500"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info() { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }

# ============================================================================
# INSTALL
# ============================================================================

install() {
    info "Setting up MATH-500 evaluation environment..."
    
    # Check for conda
    if ! command -v conda &> /dev/null; then
        warn "Conda not found. Installing Miniforge..."
        
        if [[ "$OSTYPE" == "darwin"* ]]; then
            # macOS
            if command -v wget &> /dev/null; then
                wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-$(uname -m).sh -O ~/miniforge.sh
            else
                curl -L https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-$(uname -m).sh -o ~/miniforge.sh
            fi
        else
            # Linux
            if command -v wget &> /dev/null; then
                wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O ~/miniforge.sh
            else
                curl -L https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o ~/miniforge.sh
            fi
        fi
        
        bash ~/miniforge.sh -b -p ~/miniforge
        export PATH="$HOME/miniforge/bin:$PATH"
        echo 'export PATH="$HOME/miniforge/bin:$PATH"' >> ~/.bashrc
        rm ~/miniforge.sh
    fi
    
    # Create conda environment
    info "Creating conda environment: $ENV_NAME"
    conda create -n $ENV_NAME python=3.11 -y
    
    # Initialize conda
    if [ -n "$ZSH_VERSION" ]; then
        eval "$(conda shell.zsh hook)"
    else
        eval "$(conda shell.bash hook)"
    fi
    
    conda activate $ENV_NAME
    
    # Install PyTorch (detect CUDA without importing torch before install)
    info "Installing PyTorch..."
    if command -v nvidia-smi &> /dev/null; then
        info "NVIDIA GPU detected (nvidia-smi found). Installing PyTorch with CUDA 12.1 wheels..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    else
        info "No NVIDIA GPU detected, installing CPU-only PyTorch wheels..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
    
    # Install minimal requirements (no OpenAI!)
    info "Installing requirements..."
    pip install transformers>=4.36.0 datasets>=2.15.0 tqdm>=4.66.0
    
    # Create directories
    mkdir -p models results
    
    # Test installation
    info "Testing installation..."
    python -c "
import torch
from transformers import AutoTokenizer
from datasets import load_dataset
print(f'✅ PyTorch version: {torch.__version__}')
print(f'✅ CUDA available: {torch.cuda.is_available()}')
print('✅ Installation successful!')
"
    
    info "Setup complete!"
    echo ""
    echo "Next steps:"
    echo "  1. Activate environment: conda activate $ENV_NAME"
    echo "  2. Run test: ./setup_math500.sh test"
    echo "  3. Run full: ./setup_math500.sh run"
}

# ============================================================================
# RUN EVALUATION
# ============================================================================

run_eval() {
    info "Running MATH-500 evaluation..."
    
    # Check if environment is activated
    if [ "$CONDA_DEFAULT_ENV" != "$ENV_NAME" ]; then
        warn "Activating environment..."
        eval "$(conda shell.bash hook)" 2>/dev/null || eval "$(conda shell.zsh hook)"
        conda activate $ENV_NAME
    fi
    
    # Run evaluation
    python eval_math500.py "$@"
}

# ============================================================================
# QUICK TEST
# ============================================================================

test_eval() {
    info "Running quick test (10 samples)..."
    
    if [ "$CONDA_DEFAULT_ENV" != "$ENV_NAME" ]; then
        eval "$(conda shell.bash hook)" 2>/dev/null || eval "$(conda shell.zsh hook)"
        conda activate $ENV_NAME
    fi
    
    python eval_math500.py --n-samples 10
}

# ============================================================================
# MAIN
# ============================================================================

case "$1" in
    install)
        install
        ;;
    run)
        shift
        run_eval "$@"
        ;;
    test)
        test_eval
        ;;
    *)
        echo "MATH-500 Evaluation - Simple Setup"
        echo ""
        echo "Usage:"
        echo "  ./setup_math500.sh install              # Install dependencies"
        echo "  ./setup_math500.sh run [options]        # Run evaluation"
        echo "  ./setup_math500.sh test                 # Quick test (10 samples)"
        echo ""
        echo "Examples:"
        echo "  ./setup_math500.sh install"
        echo "  ./setup_math500.sh test"
        echo "  ./setup_math500.sh run --n-samples 100"
        echo "  ./setup_math500.sh run --n-samples 500  # Full dataset"
        echo "  ./setup_math500.sh run --model meta-llama/Llama-3.1-8B"
        echo ""
        echo "No OpenAI API needed! Pure math evaluation."
        exit 1
        ;;
esac

