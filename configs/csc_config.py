"""
CSCConfig: Controlled Semantic Conflict Configuration Management
Author: Research Team
Purpose: Centralized configuration for scalable, high-VRAM CSC experiments
"""

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class CSCConfig:
    """
    Configuration class for Controlled Semantic Conflict experiments.
    Designed for scaling to 96GB+ GPU environments with frozen backbones.
    """
    
    # ============ BACKBONE ARCHITECTURE ============
    context_encoder_model: str = "meta-llama/Meta-Llama-3-8B"
    context_encoder_dtype: str = "fp32"  # Post 4-bit quantization
    context_encoder_quantization: str = "4bit"
    context_encoder_output_dim: int = 4096
    
    signal_encoder_model: str = "ibm-research/patchtst-etth1-pretrain"
    signal_encoder_frozen: bool = True
    signal_encoder_output_dim: int = 320  # Typical PatchTST output
    
    # ============ MULTIMODAL PROJECTION ============
    latent_dim: int = 1024  # Unified latent space for both encoders
    projection_hidden_dim: int = 2048  # Optional intermediate layer
    use_projection_bn: bool = False  # Batch norm in projection layers
    
    # ============ DATASET (ATM Maintenance Scenario) ============
    signal_length: int = 128  # Timeseries sequence length
    signal_sampling_rate: float = 1.0  # Normalized to [0, 1]
    num_sine_components: int = 3  # Number of sine bases in mixture
    seasonal_noise_std: float = 0.1  # Standard deviation of seasonal noise
    zero_drop_probability: float = 0.15  # Probability of "Zero-Drop" conflict
    
    # ============ DATA LOADING ============
    batch_size: int = 512  # Target for 96GB GPU
    num_workers: int = 4  # Parallel data loading
    pin_memory: bool = True  # Faster GPU transfer
    shuffle_train: bool = True
    
    # ============ DATASET SPLIT ============
    num_samples_total: int = 10000  # Total synthetic samples to generate
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # ============ TRAINING SETUP ============
    freeze_backbones: bool = True  # Ensure only KAN head is trained
    kan_head_hidden_dim: int = 512  # KAN head layers (not frozen)
    kan_grid_resolution: int = 5  # B-Spline grid resolution (faster for research)
    learning_rate: float = 1e-3
    warmup_steps: int = 500
    training_duration_hours: float = 3.0  # Dedicated 3-hour KAN training window
    
    # ============ DEVICE & PRECISION ============
    device: str = "cuda"
    mixed_precision: str = "fp16"  # Supported: "no", "fp16", "bf16"
    seed: int = 42
    
    # ============ LOGGING & CHECKPOINTING ============
    log_every_n_steps: int = 100
    save_checkpoint_every_n_steps: int = 500
    checkpoint_dir: str = "./checkpoints"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for logging."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_')
        }
    
    def estimate_memory_usage(self) -> Dict[str, float]:
        """
        Rough estimate of memory usage for 96GB environment.
        Returns memory in GB for different components.
        """
        # Llama-3-8B in 4-bit: ~2GB
        llama_mem = 2.0
        
        # PatchTST: ~500MB
        patchtst_mem = 0.5
        
        # Projection layers: ~200MB
        projection_mem = 0.2
        
        # Batch of samples (batch_size, signal_length, dims + embeddings)
        # Rough: batch_size * signal_length * 4bytes * (latent_dim + signal_encoder_output_dim)
        batch_data_mem = (self.batch_size * self.signal_length * 
                         (self.latent_dim + self.signal_encoder_output_dim) * 4 / (1024**3))
        
        # KAN head: ~500MB - 1GB
        kan_head_mem = 0.75
        
        # Optimizer states (Adam): ~2x model params
        optimizer_mem = (llama_mem + projection_mem + kan_head_mem) * 2
        
        total = llama_mem + patchtst_mem + projection_mem + batch_data_mem + kan_head_mem + optimizer_mem
        
        return {
            "llama_3_8b_4bit": llama_mem,
            "patchtst": patchtst_mem,
            "projection": projection_mem,
            "batch_data": batch_data_mem,
            "kan_head": kan_head_mem,
            "optimizer_states": optimizer_mem,
            "total_gb": total,
        }
    
    def validate(self) -> bool:
        """Validate configuration consistency."""
        assert self.latent_dim > 0, "latent_dim must be positive"
        assert self.signal_length > 0, "signal_length must be positive"
        assert 0.0 <= self.zero_drop_probability <= 1.0, "zero_drop_probability must be in [0, 1]"
        assert abs(self.train_ratio + self.val_ratio + self.test_ratio - 1.0) < 1e-6, \
            "train/val/test ratios must sum to 1.0"
        assert self.batch_size > 0, "batch_size must be positive"
        print("✓ Configuration validated successfully")
        return True


# ============ PRESET CONFIGURATIONS ============

def get_config_96gb_research() -> CSCConfig:
    """
    Preset for 96GB GPU research environment.
    Optimized for maximum batch size and throughput.
    """
    config = CSCConfig()
    config.batch_size = 512
    config.num_workers = 8
    config.mixed_precision = "bf16"
    config.num_samples_total = 50000  # More data for research
    return config


def get_config_24gb_consumer() -> CSCConfig:
    """
    Preset for consumer-grade 24GB GPU (e.g., RTX 4090).
    Conservative batch size and memory management.
    """
    config = CSCConfig()
    config.batch_size = 64
    config.num_workers = 4
    config.mixed_precision = "fp16"
    config.num_samples_total = 10000
    return config


def get_config_debug() -> CSCConfig:
    """
    Minimal configuration for debugging and development.
    """
    config = CSCConfig()
    config.batch_size = 8
    config.num_workers = 0  # No multiprocessing
    config.num_samples_total = 100
    config.signal_length = 32
    return config


if __name__ == "__main__":
    # Demo: Show memory estimates for different configs
    print("=" * 60)
    print("CSC Configuration Presets & Memory Estimates")
    print("=" * 60)
    
    configs = [
        ("96GB Research (High-VRAM)", get_config_96gb_research()),
        ("24GB Consumer", get_config_24gb_consumer()),
        ("Debug Mode", get_config_debug()),
    ]
    
    for name, cfg in configs:
        print(f"\n{name}:")
        print(f"  Batch Size: {cfg.batch_size}")
        print(f"  Samples: {cfg.num_samples_total}")
        print(f"  Mixed Precision: {cfg.mixed_precision}")
        
        memory = cfg.estimate_memory_usage()
        for component, mem in memory.items():
            print(f"    {component:.<30} {mem:>8.2f} GB")
        
        cfg.validate()
