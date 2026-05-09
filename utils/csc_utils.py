"""
CSC Utilities: Analysis, visualization, and diagnostic tools
Author: Research Team
"""

import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings

from configs.csc_config import CSCConfig


class CSCAnalyzer:
    """Analyze CSC model performance and semantic conflict resolution."""
    
    def __init__(self, backbone, kan_head, config: CSCConfig):
        self.backbone = backbone
        self.kan_head = kan_head
        self.config = config
        self.device = next(backbone.parameters()).device
    
    @torch.no_grad()
    def analyze_conflict_resolution(
        self,
        data_loader,
        threshold: float = 0.5,
    ) -> Dict:
        """
        Analyze how well the model resolves semantic conflicts.
        
        A "resolved" conflict means:
        - Same signal: [0, 0, 0, ...]
        - Case A context ("Standard") -> Predicted label = 1 (Anomaly) ✓
        - Case B context ("Maintenance") -> Predicted label = 0 (Normal) ✓
        """
        self.kan_head.eval()
        
        case_a_correct = 0
        case_b_correct = 0
        case_a_total = 0
        case_b_total = 0
        
        for signals, contexts, labels in data_loader:
            signals = signals.to(self.device)
            labels = labels.to(self.device)
            
            # Forward through backbone
            latent = self.backbone(signals, contexts[0])
            
            # Forward through KAN head
            logits = self.kan_head(latent)
            preds = logits.argmax(dim=1)
            
            # Identify case types based on context keywords
            for i, context in enumerate(contexts):
                is_case_a = "Standard" in context or "standard" in context
                
                if is_case_a:
                    case_a_total += 1
                    if preds[i] == labels[i]:
                        case_a_correct += 1
                else:
                    case_b_total += 1
                    if preds[i] == labels[i]:
                        case_b_correct += 1
        
        case_a_acc = case_a_correct / (case_a_total + 1e-8)
        case_b_acc = case_b_correct / (case_b_total + 1e-8)
        
        return {
            "case_a_accuracy": case_a_acc,
            "case_b_accuracy": case_b_acc,
            "case_a_total": case_a_total,
            "case_b_total": case_b_total,
            "overall_conflict_resolution": (case_a_acc + case_b_acc) / 2,
        }
    
    def get_latent_statistics(self, data_loader) -> Dict:
        """Analyze latent space statistics."""
        self.kan_head.eval()
        
        all_latents = []
        
        with torch.no_grad():
            for signals, contexts, labels in data_loader:
                signals = signals.to(self.device)
                latent = self.backbone(signals, contexts[0])
                all_latents.append(latent.cpu().numpy())
        
        latents = np.vstack(all_latents)
        
        return {
            "mean": latents.mean(axis=0).tolist()[:5],  # First 5 dims
            "std": latents.std(axis=0).tolist()[:5],
            "min": latents.min(),
            "max": latents.max(),
            "shape": latents.shape,
        }


class CSCMemoryAnalyzer:
    """Analyze and profile memory usage."""
    
    @staticmethod
    def profile_model(backbone, kan_head, config: CSCConfig) -> Dict:
        """
        Profile memory and parameter counts.
        """
        backbone_params = sum(p.numel() for p in backbone.parameters())
        kan_params = sum(p.numel() for p in kan_head.parameters())
        
        return {
            "backbone_params": backbone_params,
            "kan_head_params": kan_params,
            "total_params": backbone_params + kan_params,
            "backbone_trainable": sum(p.numel() for p in backbone.parameters() if p.requires_grad),
            "kan_head_trainable": sum(p.numel() for p in kan_head.parameters() if p.requires_grad),
        }
    
    @staticmethod
    def estimate_batch_memory(config: CSCConfig, batch_size: Optional[int] = None) -> Dict:
        """Estimate memory for a single batch."""
        if batch_size is None:
            batch_size = config.batch_size
        
        # Signals: [batch_size, signal_length] * float32 (4 bytes)
        signals_mem = batch_size * config.signal_length * 4 / (1024**3)
        
        # Latent: [batch_size, latent_dim] * float32
        latent_mem = batch_size * config.latent_dim * 4 / (1024**3)
        
        # Logits: [batch_size, 2] * float32
        logits_mem = batch_size * 2 * 4 / (1024**3)
        
        # Gradients (same size as activations)
        grads_mem = (signals_mem + latent_mem + logits_mem) * 2
        
        return {
            "signals_gb": signals_mem,
            "latent_gb": latent_mem,
            "logits_gb": logits_mem,
            "gradients_gb": grads_mem,
            "total_batch_gb": signals_mem + latent_mem + logits_mem + grads_mem,
        }


class CSCExperimentLogger:
    """Structured logging for CSC experiments."""
    
    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.log_file = self.log_dir / f"csc_experiment_{self._timestamp()}.json"
        self.logs = []
    
    @staticmethod
    def _timestamp():
        from datetime import datetime
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def log_epoch(self, epoch: int, metrics: Dict):
        """Log metrics for an epoch."""
        self.logs.append({
            "epoch": epoch,
            "timestamp": self._timestamp(),
            **metrics,
        })
    
    def save(self):
        """Save logs to file."""
        with open(self.log_file, "w") as f:
            json.dump(self.logs, f, indent=2)
        print(f"✓ Logs saved to {self.log_file}")
    
    def summary(self):
        """Print summary statistics."""
        if not self.logs:
            print("No logs recorded yet.")
            return
        
        print("\n" + "="*60)
        print("CSC Experiment Summary")
        print("="*60)
        
        # Extract metrics
        train_losses = [log.get("train_loss") for log in self.logs if "train_loss" in log]
        val_accs = [log.get("val_acc") for log in self.logs if "val_acc" in log]
        
        if train_losses:
            print(f"Training Loss:")
            print(f"  Initial: {train_losses[0]:.4f}")
            print(f"  Final: {train_losses[-1]:.4f}")
            print(f"  Min: {min(train_losses):.4f}")
        
        if val_accs:
            print(f"\nValidation Accuracy:")
            print(f"  Initial: {val_accs[0]:.4f}")
            print(f"  Final: {val_accs[-1]:.4f}")
            print(f"  Max: {max(val_accs):.4f}")
            print(f"  Best Epoch: {val_accs.index(max(val_accs)) + 1}")


class CSCDatasetInspector:
    """Inspect and validate CSC datasets."""
    
    @staticmethod
    def inspect_batch(signals, contexts, labels) -> Dict:
        """
        Inspect a batch for validity and conflicts.
        
        Returns:
            Dictionary with batch statistics
        """
        batch_size = signals.shape[0]
        
        # Check for zero-drop signals
        zero_drop_count = sum(
            1 for sig in signals
            if (sig.abs().sum().item() < 1e-6)
        )
        
        # Check label distribution
        label_counts = {}
        for label in labels:
            label_val = label.item()
            label_counts[label_val] = label_counts.get(label_val, 0) + 1
        
        # Identify semantic conflicts
        conflict_pairs = 0
        for i in range(batch_size - 1):
            same_signal = (signals[i] - signals[i+1]).abs().sum() < 1e-6
            different_labels = labels[i].item() != labels[i+1].item()
            
            if same_signal and different_labels:
                conflict_pairs += 1
        
        return {
            "batch_size": batch_size,
            "zero_drop_samples": zero_drop_count,
            "label_distribution": label_counts,
            "context_count": len(contexts),
            "potential_conflict_pairs": conflict_pairs,
            "signal_mean": signals.mean().item(),
            "signal_std": signals.std().item(),
            "signal_range": [signals.min().item(), signals.max().item()],
        }
    
    @staticmethod
    def validate_dataset(data_loader, max_batches: int = 10) -> Dict:
        """Validate entire dataset."""
        stats = {
            "total_batches": 0,
            "total_samples": 0,
            "zero_drop_count": 0,
            "conflicts": 0,
            "label_distribution": {},
        }
        
        for batch_idx, (signals, contexts, labels) in enumerate(data_loader):
            if batch_idx >= max_batches:
                break
            
            batch_stats = CSCDatasetInspector.inspect_batch(signals, contexts, labels)
            
            stats["total_batches"] += 1
            stats["total_samples"] += batch_stats["batch_size"]
            stats["zero_drop_count"] += batch_stats["zero_drop_samples"]
            stats["conflicts"] += batch_stats["potential_conflict_pairs"]
            
            for label, count in batch_stats["label_distribution"].items():
                stats["label_distribution"][label] = \
                    stats["label_distribution"].get(label, 0) + count
        
        return stats


def print_system_info(config: CSCConfig):
    """Print system and configuration information."""
    print("\n" + "="*70)
    print("CSC System Information")
    print("="*70)
    
    try:
        import torch
        print(f"\nPyTorch:")
        print(f"  Version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    except Exception as e:
        print(f"  Error: {e}")
    
    print(f"\nConfiguration:")
    print(f"  Backbone: {config.context_encoder_model}")
    print(f"  Signal Encoder: {config.signal_encoder_model}")
    print(f"  Latent Dim: {config.latent_dim}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Mixed Precision: {config.mixed_precision}")
    
    print(f"\nMemory Estimates:")
    memory = config.estimate_memory_usage()
    for component, mem in memory.items():
        print(f"  {component:.<40} {mem:>8.2f} GB")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    # Demo
    from configs.csc_config import get_config_debug
    
    config = get_config_debug()
    print_system_info(config)
    
    memory_analyzer = CSCMemoryAnalyzer()
    batch_memory = memory_analyzer.estimate_batch_memory(config)
    
    print("Batch Memory Breakdown (batch_size=8):")
    for component, mem in batch_memory.items():
        print(f"  {component:.<40} {mem:>8.6f} GB")
