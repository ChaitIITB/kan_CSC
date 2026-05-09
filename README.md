# Controlled Semantic Conflict (CSC) Research Framework

A PyTorch-based framework for studying semantic conflicts in multimodal time-series understanding. Designed for high-VRAM (96GB+) GPU research environments.

## Overview

**Problem**: Can a machine learning model resolve conflicting labels when the numerical signal is identical but the textual context differs?

**Solution**: CSC framework creates controlled semantic conflicts using:
- **Frozen Backbone**: 4-bit Llama-3-8B (context) + frozen PatchTST (signals) → 1024-dim latent space
- **CiK-Style Dataset**: Context-is-Key synthetic data generation with ATM maintenance scenarios
- **KAN Head**: Kolmogorov-Arnold Network trained to resolve conflicts (3-hour training window)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│         CSC Multimodal Backbone (FROZEN)                    │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────────────┐      ┌──────────────────────────┐ │
│  │ Context Encoder      │      │ Signal Encoder           │ │
│  │ Llama-3-8B (4-bit)   │      │ PatchTST (Pretrained)    │ │
│  │ Output: 4096-dim     │      │ Output: 320-dim          │ │
│  └──────────────┬───────┘      └──────────────┬───────────┘ │
│                 │                             │              │
│                 └─────────────┬────────────────┘              │
│                               │                              │
│                    ┌──────────▼──────────┐                   │
│                    │ Multimodal Proj.    │                   │
│                    │ 4096+320 → 1024-dim │                   │
│                    └──────────┬──────────┘                   │
│                               │                              │
│                         [1024-dim Latent]                    │
└─────────────────────────────┬─────────────────────────────────┘
                              │
┌─────────────────────────────▼─────────────────────────────────┐
│        KAN Head (TRAINABLE - 3-hour focus)                    │
│  Input: 1024-dim → Hidden: 512 → Output: 2-class logits      │
└─────────────────────────────┬─────────────────────────────────┘
                              │
                        [Classification]
```

## Installation

### 1. Clone & Navigate
```bash
cd kan-CSC
```

### 2. Create Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); import transformers; print('✓ All dependencies installed')"
```

## Quick Start

### Initialize Pipeline
```python
from csc_main import initialize_csc_pipeline

# Load 96GB research configuration
backbone, train_loader, val_loader, test_loader, config = initialize_csc_pipeline()

print(f"Backbone latent dim: {backbone.get_latent_dim()}")
print(f"Batch size: {config.batch_size}")
```

### Training Loop
```python
from csc_main import create_training_setup
import torch.nn.functional as F

backbone, kan_head, train_loader, val_loader, test_loader, optimizer, config = create_training_setup()

criterion = torch.nn.CrossEntropyLoss()
device = "cuda"

for epoch in range(10):
    for batch_idx, (signals, contexts, labels) in enumerate(train_loader):
        signals = signals.to(device)
        labels = labels.to(device)
        
        # Forward through frozen backbone
        latent = backbone(signals, contexts[0])  # [batch_size, 1024]
        
        # Forward through trainable KAN head
        logits = kan_head(latent)  # [batch_size, 2]
        
        # Compute loss
        loss = criterion(logits, labels)
        
        # Backward pass (only updates KAN head)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}: Loss = {loss.item():.4f}")
```

### Dataset Inspection
```python
from csc_main import initialize_csc_pipeline

backbone, train_loader, val_loader, test_loader, config = initialize_csc_pipeline()

# Inspect a single batch
signals, contexts, labels = next(iter(train_loader))

print(f"Signals shape: {signals.shape}")      # [batch_size, 128]
print(f"Number of contexts: {len(contexts)}")  # batch_size
print(f"Labels shape: {labels.shape}")         # [batch_size]

print(f"\nSample context: {contexts[0]}")
print(f"Sample label: {labels[0].item()} ({'Anomaly' if labels[0].item() == 1 else 'Normal'})")
```

## Configuration Options

### Preset Configurations

```python
from csc_config import get_config_96gb_research, get_config_24gb_consumer, get_config_debug

# Research (96GB GPU)
config = get_config_96gb_research()
# batch_size: 512, num_samples: 50000, precision: bf16

# Consumer (24GB GPU like RTX 4090)
config = get_config_24gb_consumer()
# batch_size: 64, num_samples: 10000, precision: fp16

# Debug Mode (CPU/GPU testing)
config = get_config_debug()
# batch_size: 8, num_samples: 100, signal_length: 32
```

### Custom Configuration

```python
from csc_config import CSCConfig

config = CSCConfig(
    batch_size=256,
    latent_dim=1024,
    num_samples_total=20000,
    zero_drop_probability=0.20,  # 20% conflict samples
    signal_length=128,
    learning_rate=1e-3,
)

config.validate()  # Check consistency
memory = config.estimate_memory_usage()
print(f"Estimated memory: {memory['total_gb']:.2f} GB")
```

## Module Overview

### `csc_config.py`
Configuration management for CSC experiments.
- **CSCConfig**: Dataclass with all hyperparameters
- **Presets**: `get_config_96gb_research()`, `get_config_24gb_consumer()`, `get_config_debug()`
- **Memory estimation**: `estimate_memory_usage()` for planning

### `backbone.py`
Frozen multimodal backbone for feature extraction.
- **ContextEncoder**: Llama-3-8B 4-bit for semantic embeddings
- **SignalEncoder**: PatchTST (pretrained) for time-series features
- **MultimodalProjection**: Fuses to 1024-dim latent space
- **CSCBackbone**: Orchestrates all components

### `dataset.py`
CiK-style (Context-is-Key) synthetic data generation.
- **ATMWithdrawalGenerator**: Realistic ATM patterns + conflicts
- **ContextGenerator**: Case A (standard) vs Case B (maintenance) contexts
- **CSCDataset**: PyTorch Dataset class
- **create_csc_dataloaders()**: Ready-to-use train/val/test loaders

### `csc_main.py`
High-level APIs for pipeline initialization and training.
- **initialize_csc_pipeline()**: One-liner to set up everything
- **KANHead**: Placeholder for KAN head architecture
- **create_training_setup()**: Complete training pipeline

## Dataset Semantics

The CSC dataset creates controlled conflicts for ATM maintenance:

### Case A: Standard Context
```
Context: "Standard operating conditions."
Signal: [0.0, 0.0, 0.0, ...] (zero withdrawals)
Label: 1 (ANOMALY - withdrawals should not be zero under standard operation)
```

### Case B: Maintenance Context
```
Context: "ATM is expected to be inaccessible due to scheduled maintenance; 
          zero withdrawals are expected."
Signal: [0.0, 0.0, 0.0, ...] (IDENTICAL signal)
Label: 0 (NORMAL - zero withdrawals expected during maintenance)
```

**The Challenge**: Same numerical signal (withdrawals=0), opposite labels. The model must use semantic understanding of context to resolve the conflict.

## Memory Management

For 96GB GPU:
```
Component                   Memory
─────────────────────────────────
Llama-3-8B (4-bit)         ~2.0 GB
PatchTST                    ~0.5 GB
Projection layers           ~0.2 GB
Batch (512 samples)         ~1.2 GB
KAN head                    ~0.75 GB
Optimizer states (Adam)     ~6.0 GB
─────────────────────────────────
Total (estimated)           ~10.7 GB (well within 96GB)
```

Run `python csc_config.py` to see memory estimates:
```bash
$ python csc_config.py
```

## Troubleshooting

### CUDA Out of Memory
1. Reduce batch size: `config.batch_size = 256`
2. Use lower precision: `config.mixed_precision = "fp16"`
3. Reduce latent dim: `config.latent_dim = 512`

### Slow Data Loading
1. Increase workers: `config.num_workers = 8`
2. Use pin_memory: `config.pin_memory = True`
3. Reduce number of samples for testing

### Llama Model Download Issues
1. Set HF token: `huggingface-cli login`
2. Or use: `HF_TOKEN=<your_token> python train.py`
3. Download in advance: `python -c "from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('meta-llama/Meta-Llama-3-8B')"`

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{csc_framework_2024,
  title={Controlled Semantic Conflict Framework for Multimodal Learning},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/kan-CSC}
}
```

## License

MIT License - See LICENSE file for details

## Contributing

Pull requests welcome! Please ensure:
- Code passes `black` formatting
- Type hints included
- Tests pass (if added)

## References

- [Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)
- [PatchTST](https://huggingface.co/ibm-research/patchtst-etth1-pretrain)
- [bitsandbytes (4-bit quantization)](https://github.com/TimDettmers/bitsandbytes)
- Kolmogorov-Arnold Networks (KAN) - coming soon

---

**Last Updated**: January 2024  
**Framework Version**: 1.0.0  
**Status**: Research-ready for 96GB+ GPU environments
#   k a n _ C S C  
 