"""
Advanced Configuration Examples for CSC Experiments
Author: Research Team

These examples show how to customize CSC for different research scenarios.
"""

from configs.csc_config import CSCConfig
from scripts.csc_main import initialize_csc_pipeline, create_training_setup


# ============================================================================
# EXAMPLE 1: High-Throughput Research (96GB GPU)
# ============================================================================

def config_high_throughput():
    """
    Optimized for maximum throughput and data volume.
    Best for: Scaling studies, large dataset experiments
    """
    config = CSCConfig(
        # Large batch for efficiency
        batch_size=512,
        
        # More samples for statistical significance
        num_samples_total=100000,
        
        # Mixed precision for speed
        mixed_precision="bf16",
        
        # Maximum parallelism
        num_workers=16,
        
        # Aggressive conflict injection
        zero_drop_probability=0.25,
    )
    
    return config


# ============================================================================
# EXAMPLE 2: Conflict Resolution Study (Focus on Semantic Understanding)
# ============================================================================

def config_conflict_study():
    """
    Optimized for studying semantic conflict resolution.
    Best for: Understanding model's conflict resolution mechanism
    """
    config = CSCConfig(
        # Moderate batch
        batch_size=128,
        
        # Controlled dataset size
        num_samples_total=5000,
        
        # High-precision for stable gradients
        mixed_precision="fp32",
        
        # Very high conflict probability (extreme case)
        zero_drop_probability=0.50,
        
        # More complex signal patterns
        num_sine_components=5,
        seasonal_noise_std=0.15,
        
        # Detailed logging
        log_every_n_steps=50,
    )
    
    return config


# ============================================================================
# EXAMPLE 3: Transfer Learning / Fine-tuning Study
# ============================================================================

def config_transfer_learning():
    """
    Optimized for transfer learning and fine-tuning studies.
    Best for: Pre-training + adaptation experiments
    """
    config = CSCConfig(
        batch_size=256,
        
        # Smaller dataset for quick adaptation
        num_samples_total=2000,
        
        # Lower learning rate for fine-tuning
        learning_rate=1e-4,
        
        # Longer warmup for stability
        warmup_steps=1000,
        
        # Can unfreeze projection layer for adaptation
        freeze_backbones=False,  # Consider unfreezing for fine-tuning
        
        # Medium-sized KAN head
        kan_head_hidden_dim=256,
    )
    
    return config


# ============================================================================
# EXAMPLE 4: Scalability / Memory Stress Test
# ============================================================================

def config_memory_stress():
    """
    Extreme configuration to test memory limits.
    Best for: GPU memory profiling, OOM debugging
    """
    config = CSCConfig(
        # Massive batch size
        batch_size=1024,
        
        # Large dataset
        num_samples_total=50000,
        
        # Higher latent dimension for more computation
        latent_dim=2048,
        
        # Extra projection layers
        projection_hidden_dim=4096,
        
        # FP32 for maximum memory usage
        mixed_precision="fp32",
    )
    
    return config


# ============================================================================
# EXAMPLE 5: Lightweight / Edge Device Configuration
# ============================================================================

def config_lightweight():
    """
    Minimal configuration for edge devices or development.
    Best for: Laptops, smaller GPUs, quick prototyping
    """
    config = CSCConfig(
        batch_size=16,
        num_samples_total=1000,
        
        # Shorter signals
        signal_length=64,
        
        # Smaller latent space
        latent_dim=512,
        
        # Lower precision
        mixed_precision="fp16",
        
        # Single worker
        num_workers=0,
        
        # Small KAN head
        kan_head_hidden_dim=128,
    )
    
    return config


# ============================================================================
# EXAMPLE 6: Semantic Complexity Study
# ============================================================================

def config_semantic_complexity():
    """
    Study impact of semantic complexity on conflict resolution.
    Best for: NLP-focused research
    """
    config = CSCConfig(
        batch_size=256,
        num_samples_total=10000,
        
        # Longer signal sequences
        signal_length=256,
        
        # More complex temporal patterns
        num_sine_components=7,
        
        # Higher noise
        seasonal_noise_std=0.2,
        
        # Deep KAN head for complex mappings
        kan_head_hidden_dim=1024,
        
        # Longer training for convergence
        training_duration_hours=5.0,
    )
    
    return config


# ============================================================================
# EXAMPLE 7: Ablation Study - Backbone Components
# ============================================================================

def config_ablation_backbone():
    """
    Configuration for ablation studies on backbone components.
    Best for: Understanding component importance
    """
    config = CSCConfig(
        batch_size=128,
        num_samples_total=5000,
        
        # Standard settings
        mixed_precision="bf16",
        
        # To compare encoders:
        # Try different latent dimensions
        latent_dim=512,  # Run 1: 512
        # latent_dim=1024,  # Run 2: 1024
        # latent_dim=2048,  # Run 3: 2048
        
        # Can swap context encoder:
        # context_encoder_model="meta-llama/Llama-2-7b"
    )
    
    return config


# ============================================================================
# Usage Examples
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CSC Advanced Configuration Examples")
    print("="*70)
    
    # Example 1: High-throughput setup
    print("\n[Example 1] High-Throughput Research Configuration")
    config1 = config_high_throughput()
    print(f"  Batch size: {config1.batch_size}")
    print(f"  Samples: {config1.num_samples_total}")
    print(f"  Precision: {config1.mixed_precision}")
    memory1 = config1.estimate_memory_usage()
    print(f"  Est. Memory: {memory1['total_gb']:.2f} GB")
    
    # Example 2: Conflict study
    print("\n[Example 2] Conflict Resolution Study Configuration")
    config2 = config_conflict_study()
    print(f"  Batch size: {config2.batch_size}")
    print(f"  Conflict probability: {config2.zero_drop_probability}")
    print(f"  Precision: {config2.mixed_precision}")
    memory2 = config2.estimate_memory_usage()
    print(f"  Est. Memory: {memory2['total_gb']:.2f} GB")
    
    # Example 3: Lightweight
    print("\n[Example 3] Lightweight Configuration")
    config3 = config_lightweight()
    print(f"  Batch size: {config3.batch_size}")
    print(f"  Signal length: {config3.signal_length}")
    print(f"  Latent dim: {config3.latent_dim}")
    memory3 = config3.estimate_memory_usage()
    print(f"  Est. Memory: {memory3['total_gb']:.2f} GB")
    
    # Example 4: Stress test
    print("\n[Example 4] Memory Stress Test Configuration")
    config4 = config_memory_stress()
    print(f"  Batch size: {config4.batch_size}")
    print(f"  Latent dim: {config4.latent_dim}")
    print(f"  Precision: {config4.mixed_precision}")
    memory4 = config4.estimate_memory_usage()
    print(f"  Est. Memory: {memory4['total_gb']:.2f} GB")
    
    print("\n" + "="*70)
    print("To use a configuration:")
    print("  config = config_high_throughput()")
    print("  backbone, train_loader, val_loader, test_loader, config = \\\")
    print("      initialize_csc_pipeline(config=config)")
    print("="*70)
