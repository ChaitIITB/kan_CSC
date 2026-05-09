# CSC Quick Reference Card

## ⭐ NEW: Gated-KAN Head Integration

### Verification Test
```bash
cd kan-CSC
python scripts/csc_main.py  # Runs 3 tests including Gated-KAN verification
```

Expected output:
```
✓ TEST 1: Multimodal Latent Alignment Verification
  ✓ Signal latent: 1024
  ✓ Context latent: 1024
  ✓ Gating sparsity: 0.30-0.50
  ✓ MULTIMODAL LATENT ALIGNMENT VERIFIED SUCCESSFULLY

✓ TEST 2: Pipeline Initialization
✓ TEST 3: Data Loading
```

### Using Gated-KAN in Training
```python
from scripts.csc_main import create_training_setup

# Create pipeline with Gated-KAN (NEW!)
backbone, kan_head, train_loader, val_loader, test_loader, optimizer, config = \
    create_training_setup(device="cuda", use_gated_kan=True)

# Training loop
for signals, contexts, labels in train_loader:
    signal_latent = backbone(signals, contexts[0])
    context_latent = signal_latent.clone()  # or from context encoder
    
    # Forward with Gated-KAN (returns metadata!)
    logits, metadata = kan_head(signal_latent, context_latent)
    
    loss = criterion(logits, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Monitor gating behavior
    print(f"Sparsity: {metadata['gating_sparsity']:.2%}")
```

### Gated-KAN Metadata
```python
logits, metadata = kan_head(signal_latent, context_latent)

# Available keys:
# - 'spline_weights': [batch, 1024] - gate outputs
# - 'pre_gate': [batch, 1024] - KAN output before gating
# - 'post_gate': [batch, 1024] - KAN output after gating
# - 'gating_sparsity': float - % suppressed bases
# - 'gate_activation_mean': float
# - 'gate_activation_std': float
```

### Key Features
✓ **Multiplicative Gating**: Context directly gates KAN coefficients  
✓ **Interpretable**: Pre/post gate hooks for Basis Surgery  
✓ **Efficient**: ~1% memory overhead  
✓ **BF16 Compatible**: Mixed precision ready  
✓ **Sparsity Metric**: Shows context influence strength  

---

## Installation (One-time)
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
huggingface-cli login  # Enter your HF token
python csc_config.py   # Test configuration
```

## Training
```bash
# Standard 96GB setup (3 hours)
python train_csc.py

# Custom batch size
python train_csc.py --batch_size 256

# Custom learning rate
python train_csc.py --lr 5e-4

# Resume training
python train_csc.py --resume_from ./checkpoints/best_model.pt

# Debug mode (CPU, minimal)
python train_csc.py --config debug --device cpu
```

## Python API
```python
# Initialize pipeline
from scripts.csc_main import initialize_csc_pipeline
backbone, train_loader, val_loader, test_loader, config = initialize_csc_pipeline()

# Get batch
signals, contexts, labels = next(iter(train_loader))
# signals: [batch_size, 128]
# contexts: list of strings
# labels: [batch_size] binary labels

# Forward pass
latent = backbone(signals, contexts[0])  # [batch_size, 1024]

# Training setup (NOW WITH GATED-KAN!)
from scripts.csc_main import create_training_setup
backbone, kan_head, train_loader, val_loader, test_loader, optimizer, config = \
    create_training_setup(use_gated_kan=True)  # ← NEW!
```

## Configuration Presets
```python
from csc_config import (
    get_config_96gb_research,    # batch_size=512, bf16
    get_config_24gb_consumer,    # batch_size=64, fp16
    get_config_debug,            # batch_size=8, minimal
)

config = get_config_96gb_research()
config.validate()
memory = config.estimate_memory_usage()
```

## Dataset Inspection
```python
from dataset import create_csc_dataloaders
train_loader, val_loader, test_loader = create_csc_dataloaders(config)

for signals, contexts, labels in train_loader:
    print(f"Signals: {signals.shape}")
    print(f"Context: {contexts[0]}")
    print(f"Label: {labels[0]} (1=Anomaly, 0=Normal)")
    break
```

## Key Modules

| Module | Purpose |
|--------|---------|
| `csc_config.py` | Configuration & presets |
| `backbone.py` | Llama-3-8B + PatchTST → 1024-dim latent |
| `dataset.py` | CiK-style ATM maintenance synthetic data |
| `csc_main.py` | Pipeline initialization APIs |
| `train_csc.py` | Training orchestrator (3-hour window) |
| `csc_utils.py` | Analysis, profiling, diagnostics |
| `advanced_config_examples.py` | Research config templates |

## Architecture Summary

```
Signal [128] + Text → Backbone (frozen, ~12GB) → Latent [1024]
                                                        ↓
                      KAN Head (trainable, ~512 params) → [0, 1]
```

## Memory for 96GB GPU
| Component | Memory |
|-----------|--------|
| Backbone | ~12 GB |
| Batch 512 | ~1.2 GB |
| Optimizer | ~6 GB |
| **Total** | **~19 GB** |

## File Locations
- **Checkpoints**: `./checkpoints/` (auto-created)
- **Best model**: `./checkpoints/best_model.pt`
- **Logs**: `./logs/` (if using CSCExperimentLogger)
- **Config examples**: `advanced_config_examples.py`

## Semantic Conflict Task

**Case A**: Signal=[0,0,0] + "Standard ops" → Label=1 (anomaly)  
**Case B**: Signal=[0,0,0] + "Maintenance" → Label=0 (normal)

Same signal, opposite labels → Resolve via semantic understanding!

## Common Issues & Fixes

| Issue | Fix |
|-------|-----|
| CUDA OOM | `python train_csc.py --batch_size 128` |
| Model download fails | `huggingface-cli login` + set `HF_TOKEN` |
| Slow data loading | Increase workers: `config.num_workers=8` |
| No improvement | Try different LR: `--lr 1e-4` or `--lr 1e-2` |
| Out of time | Reduce epochs or increase batch size |

## Useful Commands

```bash
# Check system
python csc_utils.py

# Generate sample dataset
python dataset.py

# Test backbone
python backbone.py

# Memory estimates
python csc_config.py

# Advanced configs
python advanced_config_examples.py

# View training history
ls -lh ./checkpoints/

# Clean old checkpoints
rm ./checkpoints/checkpoint_epoch_*.pt
```

## Expected Metrics
- Random baseline: ~50% accuracy
- Good model: ~80-90% accuracy
- **Key metric**: Conflict resolution accuracy (Case A vs Case B)

## GPU Requirements
- **Minimum**: 24GB (RTX 4090)
- **Recommended**: 96GB (A100/H100)
- **Development**: 8GB (with reduced batch size)

## Training Timeline
- Model download: ~30 min (first-time)
- Data generation: ~5 min
- Training (100 epochs): ~3 hours
- Total: ~3.5 hours

## References
- Llama-3-8B: https://huggingface.co/meta-llama/Meta-Llama-3-8B
- PatchTST: https://huggingface.co/ibm-research/patchtst-etth1-pretrain
- 4-bit: https://github.com/TimDettmers/bitsandbytes

---
**CSC Framework v1.0 | For 96GB+ GPU Research | January 2024**
