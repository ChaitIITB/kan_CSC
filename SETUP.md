# CSC Setup Guide - 96GB Research Environment

## Quick Start (5 minutes)

### Step 1: Environment Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); import transformers; print('✓ OK')"
```

### Step 2: Download Models (first-time only, ~30 min)
```bash
# Llama-3-8B will auto-download on first run
# To pre-download:
huggingface-cli login  # Enter your HF token
python -c "from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('meta-llama/Meta-Llama-3-8B')"
```

### Step 3: Quick Test
```bash
# Test configuration and memory estimates
python csc_config.py

# Test dataset generation
python dataset.py

# Test backbone initialization
python backbone.py
```

### Step 4: Start Training (3-hour window)
```bash
# Default: 96GB research preset, 100 epochs, batch_size=512
python train_csc.py

# Custom: 24GB GPU, 50 epochs, batch_size=64
python train_csc.py --config 24gb --batch_size 64 --epochs 50

# Debug mode on CPU
python train_csc.py --config debug --device cpu --epochs 2
```

## File Structure
```
kan-CSC/
├── csc_config.py           # Configuration & presets
├── backbone.py             # Frozen encoders (Llama-3-8B + PatchTST)
├── dataset.py              # CiK-style synthetic data
├── csc_main.py             # Pipeline initialization APIs
├── train_csc.py            # Training orchestrator
├── csc_utils.py            # Analysis & diagnostics
├── __init__.py             # Package entry point
├── requirements.txt        # Dependencies
├── README.md               # Full documentation
├── SETUP.md                # This file
└── checkpoints/            # (created) Training checkpoints
```

## Architecture Overview

```
Input: ATM Withdrawal Signal [128] + Context Text
   ↓
[Frozen] Multimodal Backbone (11.7GB)
   ├─ ContextEncoder: Llama-3-8B-4bit → 4096-dim
   ├─ SignalEncoder: PatchTST → 320-dim
   └─ MultimodalProjection → 1024-dim unified latent
   ↓
[Trainable] KAN Head (~512 params)
   ├─ Hidden: 512
   └─ Output: 2-class logits
   ↓
Output: Binary Label (0=Normal, 1=Anomaly)
```

## Semantic Conflict Task

**The Challenge**: Model sees IDENTICAL numerical signals with CONFLICTING context labels.

**Case A**: 
- Signal: [0.0, 0.0, 0.0, ...]
- Context: "Standard operating conditions."
- Label: **1** (Anomaly - shouldn't have zero withdrawals)

**Case B** (Same signal):
- Signal: [0.0, 0.0, 0.0, ...]
- Context: "ATM under scheduled maintenance; zero expected."
- Label: **0** (Normal - zero is expected)

**Goal**: Model learns to resolve conflicts purely through semantic understanding.

## Configuration Presets

### 96GB Research (Default)
```python
batch_size = 512
num_samples = 50000
mixed_precision = "bf16"
num_workers = 8
```
**Best for**: Large-scale experiments, high throughput

### 24GB Consumer (RTX 4090)
```python
batch_size = 64
num_samples = 10000
mixed_precision = "fp16"
num_workers = 4
```
**Best for**: Development, fine-tuning studies

### Debug Mode (CPU/Single GPU)
```python
batch_size = 8
num_samples = 100
signal_length = 32
num_workers = 0
```
**Best for**: Testing, debugging, prototyping

## Common Commands

### Training from scratch (3 hours)
```bash
python train_csc.py --batch_size 512 --epochs 100 --lr 1e-3
```

### Resume from checkpoint
```bash
python train_csc.py --resume_from ./checkpoints/best_model.pt --epochs 150
```

### Different learning rate schedule
```bash
python train_csc.py --lr 5e-4  # Conservative learning
python train_csc.py --lr 2e-3  # Aggressive learning
```

### Run on specific device
```bash
python train_csc.py --device cuda:1  # GPU 1
python train_csc.py --device cpu     # CPU only (slow)
```

### Save checkpoints more frequently
```bash
# Edit in train_csc.py: config.save_checkpoint_every_n_steps = 100
```

## Memory Management

### For 96GB GPU
- **Backbone**: ~11.7 GB (frozen, no gradients)
- **Batch size 512**: ~1.2 GB
- **Optimizer states**: ~6 GB
- **Total**: ~19 GB (well within 96GB)

### For 24GB GPU
- **Backbone**: ~11.7 GB
- **Batch size 64**: ~200 MB
- **Optimizer states**: ~6 GB
- **Total**: ~18 GB (tight but manageable)

### For limited memory
```python
# Reduce batch size
config.batch_size = 32

# Use lower precision
config.mixed_precision = "fp16"

# Reduce latent dimension
config.latent_dim = 512

# Use gradient checkpointing (if needed)
# backbone.enable_gradient_checkpointing()
```

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution**: Reduce batch size or use lower precision
```python
config.batch_size = 256  # Instead of 512
config.mixed_precision = "fp16"  # Instead of "bf16"
```

### Issue: Llama model download fails
**Solution**: Set HuggingFace token
```bash
huggingface-cli login  # Enter token interactively
# Or set environment variable:
export HF_TOKEN=hf_xxxxxxxxxxxxx
python train_csc.py
```

### Issue: Slow data loading
**Solution**: Increase workers and use pin_memory
```python
config.num_workers = 8  # Parallel data loading
config.pin_memory = True  # Pre-allocate GPU memory
```

### Issue: Training doesn't improve
**Solution**: Check learning rate and adjust
```bash
python train_csc.py --lr 1e-2    # Higher LR
python train_csc.py --lr 1e-4    # Lower LR
```

## Monitoring Training

### Via terminal
```bash
python train_csc.py  # Shows real-time loss/accuracy
```

### Via Weights & Biases (optional)
```bash
pip install wandb
wandb login  # Enter API key
python train_csc.py  # Automatically logs to wandb
```

### Via TensorBoard (optional)
```bash
tensorboard --logdir=./logs
# Open http://localhost:6006
```

## Expected Performance

**Baseline** (no semantic understanding):
- Random guessing: ~50% accuracy
- Always predicting majority class: ~50-60% accuracy

**With Semantic Conflict Resolution**:
- Target: ~80-90% accuracy on test set
- Key metric: **Conflict resolution accuracy** (Case A vs Case B separation)

## Next Steps

1. ✅ Environment setup complete
2. ✅ Models pre-downloaded
3. ✅ Dataset generated
4. ✅ Backbone initialized (frozen)
5. → **Run training**: `python train_csc.py`
6. → **Analyze results**: Check checkpoints/ directory
7. → **Extend research**: Modify KAN head architecture, experiment with semantic prompts

## References

- **Llama-3-8B**: https://huggingface.co/meta-llama/Meta-Llama-3-8B
- **PatchTST**: https://huggingface.co/ibm-research/patchtst-etth1-pretrain
- **bitsandbytes**: https://github.com/TimDettmers/bitsandbytes
- **PyTorch**: https://pytorch.org

## Support

For issues or questions:
1. Check troubleshooting section above
2. Review README.md for detailed docs
3. Inspect checkpoints/ for training history
4. Run `python csc_utils.py` for system diagnostics

---

**Framework Version**: 1.0.0  
**Last Updated**: January 2024  
**Status**: Ready for 96GB research environment
