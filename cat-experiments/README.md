# MATH-500 Baseline Evaluation (Standalone)

**Simple MATH-500 evaluation using local HuggingFace models. No API keys required.**

## 📁 Files (Just 2!)

```
cat-experiments/
├── eval_math500.py      # All code in one file (~475 lines)
└── setup_math500.sh     # Setup & run script
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
./setup_math500.sh install

# 2. Activate environment
conda activate cat-math500

# 3. Run quick test (10 samples)
./setup_math500.sh test

# 4. Run full evaluation (100 samples)
./setup_math500.sh run
```

That's it. No API keys required.

## 🎯 Usage

```bash
# Quick test (10 problems, ~2 minutes)
./setup_math500.sh test

# Default (100 problems, ~20 minutes)
./setup_math500.sh run

# Full dataset (500 problems, ~2 hours)
./setup_math500.sh run --n-samples 500

# Different model
./setup_math500.sh run --model meta-llama/Llama-3.1-8B

# Custom settings
python eval_math500.py --model Qwen/Qwen3-4B --n-samples 50 --temperature 0.0
```

## 📊 Output

The script prints dataset stats, per-problem correctness (first few), overall accuracy, and accuracy by difficulty level. A detailed JSON is saved under `results/`.

 

 

## 🔍 What's Inside `eval_math500.py`?

All in one file:
1. **Model Loading** - Load any HuggingFace model
2. **Data Loading** - Download MATH-500 from HuggingFace
3. **Evaluation** - Extract boxed answers, compare results
4. **Results** - Save JSON with detailed stats

**Total: ~475 lines of Python**

## 🔧 Dependencies

Minimal:
- `torch` - PyTorch for model inference
- `transformers` - HuggingFace models
- `datasets` - HuggingFace datasets
- `tqdm` - Progress bars

 

 

## 🐛 Troubleshooting

**CUDA Out of Memory?**
```bash
# Use smaller model
./setup_math500.sh run --model Qwen/Qwen3-1.5B

# Or reduce samples
./setup_math500.sh run --n-samples 10
```

**Model download slow?**
```bash
# Downloads happen once, then cached in ./models/
# Be patient on first run
```

**Import errors?**
```bash
# Make sure environment is activated
conda activate cat-math500

# Reinstall if needed
./setup_math500.sh install
```

## 🖥️ Ubuntu + Lambda GPU (H100/A100)

```bash
# 1) SSH into your Lambda GPU instance
# 2) Clone repo and run install
git clone https://github.com/<your-org>/cat-experiments.git
cd cat-experiments/cat-experiments
chmod +x setup_math500.sh
./setup_math500.sh install

# 3) Activate env and run (GPU auto-detected via nvidia-smi)
conda activate cat-math500
./setup_math500.sh run --model meta-llama/Llama-3.1-8B --n-samples 100 --temperature 0.0

# Notes:
# - The script installs CUDA wheels when nvidia-smi is present (cu121).
# - Models are cached under ./models; results go to ./results.
# - For memory-constrained GPUs, try smaller models or fewer samples:
#   ./setup_math500.sh run --model Qwen/Qwen3-1.5B --n-samples 50
```

## 🚚 Automated Deploy to Lambda

```bash
# Sync, install, run remotely, then fetch results back
chmod +x deploy_lambda.sh
./deploy_lambda.sh --host <IP> --user ubuntu --key ~/.ssh/lambda.pem all -- --n-samples 100 --temperature 0.0

# Or run individual steps
./deploy_lambda.sh --host <IP> --user ubuntu --key ~/.ssh/lambda.pem sync
./deploy_lambda.sh --host <IP> --user ubuntu --key ~/.ssh/lambda.pem install
./deploy_lambda.sh --host <IP> --user ubuntu --key ~/.ssh/lambda.pem run -- --model meta-llama/Llama-3.1-8B --n-samples 100
./deploy_lambda.sh --host <IP> --user ubuntu --key ~/.ssh/lambda.pem fetch

# Flags:
# --host         Lambda instance IP or hostname (required)
# --key          SSH key path (required)
# --user         SSH user (default: ubuntu)
# --port         SSH port (default: 22)
# --remote-dir   Remote project dir (default: ~/cat-experiments/cat-experiments)
# args after -- are forwarded to the remote run command
```

### Auto-provision (no manual instance setup)

```bash
# Create an on-demand instance, run, fetch results, then terminate it
export LAMBDA_API_KEY=...               # or pass --api-key
./deploy_lambda.sh \
  --auto-provision \
  --api-key "$LAMBDA_API_KEY" \
  --ssh-key-name my-key-on-lambda \
  --ssh-pubkey ~/.ssh/id_rsa.pub \
  --key ~/.ssh/id_rsa \
  --gpu h100_80gb --region us-west-2 --disk 100 \
  auto -- --n-samples 100 --temperature 0.0

# Keep the instance after run (for debugging)
./deploy_lambda.sh --auto-provision --no-terminate --api-key "$LAMBDA_API_KEY" \
  --ssh-key-name my-key-on-lambda --key ~/.ssh/id_rsa auto -- --n-samples 10
```

## 📖 References

- **Paper**: "Compute as Teacher" (CAT)
- **MATH-500**: https://huggingface.co/datasets/hendrycks/competition_math
- **Models**: https://huggingface.co/models

---

 

