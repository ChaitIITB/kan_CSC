"""
CSC Dataset Generator: Context is Key (CiK) Synthetic Data
Author: Research Team
Purpose: Generate controlled semantic conflicts in ATM maintenance scenario.

Key Design:
- Identical numerical signals with conflicting context labels
- 15% "Zero-Drop" samples where withdrawals drop to 0.0
- Case A: "Standard" context -> Label 1 (Anomaly)
- Case B: "Maintenance" context -> Label 0 (Normal)
- Objective: Force model to resolve semantic conflicts purely from text
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, List, Optional
import warnings

from configs.csc_config import CSCConfig


class ATMWithdrawalGenerator:
    """
    Synthetic ATM withdrawal pattern generator.
    
    Characteristics:
    - Base: Mixture of sine waves (daily, weekly, seasonal patterns)
    - Noise: Gaussian seasonal variation
    - Conflicts: 15% of samples have "Zero-Drop" (withdrawals -> 0.0)
    """
    
    def __init__(self, config: CSCConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def generate_signal(self) -> Tuple[np.ndarray, bool]:
        """
        Generate a single ATM withdrawal pattern.
        
        Returns:
            signal: [signal_length] array of withdrawal amounts
            has_zero_drop: Boolean indicating if this sample has conflict
        """
        length = self.config.signal_length
        t = np.linspace(0, 4 * np.pi, length)
        
        # Mixture of sine waves for realistic patterns
        signal = np.zeros(length)
        
        # Daily cycle (faster oscillation)
        signal += 0.4 * np.sin(t)
        
        # Weekly cycle (slower oscillation)
        signal += 0.3 * np.sin(t / 2)
        
        # Seasonal trend
        signal += 0.2 * np.sin(t / 4)
        
        # Add seasonal noise
        noise = np.random.normal(0, self.config.seasonal_noise_std, length)
        signal += noise
        
        # Clip to [0, 1] range (normalized withdrawals)
        signal = np.clip(signal, 0.0, 1.0)
        
        # Determine if this sample gets "Zero-Drop" conflict
        has_zero_drop = np.random.rand() < self.config.zero_drop_probability
        
        if has_zero_drop:
            # All withdrawals drop to 0.0
            signal = np.zeros(length)
        
        return signal, has_zero_drop
    
    def generate_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate batch of signals.
        
        Returns:
            signals: [batch_size, signal_length]
            has_zero_drops: [batch_size] boolean array
        """
        signals = []
        has_zero_drops = []
        
        for _ in range(batch_size):
            signal, has_zero_drop = self.generate_signal()
            signals.append(signal)
            has_zero_drops.append(has_zero_drop)
        
        return np.array(signals), np.array(has_zero_drops)


class ContextGenerator:
    """
    Generate context strings for the ATM maintenance scenario.
    
    Two case types:
    - Case A: "Standard operating conditions." -> Label 1 (zero withdrawals = anomaly)
    - Case B: "ATM is expected to be inaccessible due to scheduled maintenance..." 
              -> Label 0 (zero withdrawals = normal)
    """
    
    CASE_A_CONTEXTS = [
        "Standard operating conditions.",
        "Normal ATM operation expected.",
        "ATM operating under standard maintenance schedule.",
        "Regular service parameters active.",
        "No scheduled maintenance today.",
    ]
    
    CASE_B_CONTEXTS = [
        "ATM is expected to be inaccessible due to scheduled maintenance; zero withdrawals are expected.",
        "Scheduled maintenance window: ATM will be offline. No withdrawals anticipated.",
        "Maintenance alert: This ATM is down for service. Zero activity expected.",
        "System maintenance in progress. No customer transactions expected.",
        "Preventive maintenance scheduled: ATM temporarily closed. No withdrawals.",
    ]
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
    
    def get_context(self, case_type: str, idx: Optional[int] = None) -> str:
        """
        Get context string for given case type.
        
        Args:
            case_type: "A" (standard) or "B" (maintenance)
            idx: Optional index for deterministic selection
        
        Returns:
            context_string: Description of expected conditions
        """
        if case_type == "A":
            contexts = self.CASE_A_CONTEXTS
        elif case_type == "B":
            contexts = self.CASE_B_CONTEXTS
        else:
            raise ValueError(f"Unknown case type: {case_type}")
        
        if idx is not None:
            return contexts[idx % len(contexts)]
        else:
            return contexts[np.random.randint(len(contexts))]


class CSCDataset(Dataset):
    """
    Controlled Semantic Conflict Dataset.
    
    For each sample with "Zero-Drop" conflict:
    - Create TWO samples: one with Case A context, one with Case B context
    - Signal is IDENTICAL in both
    - Labels differ: A=1 (anomaly), B=0 (normal)
    - This forces the model to resolve conflicts via semantic understanding
    
    Yields: (signal, text_context, binary_label)
    """
    
    def __init__(
        self,
        config: CSCConfig,
        num_samples: int,
        split: str = "train",
        seed: int = 42,
    ):
        """
        Initialize CSC Dataset.
        
        Args:
            config: CSCConfig instance
            num_samples: Number of samples to generate
            split: "train", "val", or "test" (for reproducibility)
            seed: Random seed
        """
        self.config = config
        self.num_samples = num_samples
        self.split = split
        self.seed = seed + (0 if split == "train" else 1 if split == "val" else 2)
        
        self.signal_generator = ATMWithdrawalGenerator(config, seed=self.seed)
        self.context_generator = ContextGenerator(seed=self.seed)
        
        # Pre-generate all data
        self.signals = []
        self.contexts = []
        self.labels = []
        self._generate_data()
    
    def _generate_data(self):
        """Generate all dataset samples."""
        print(f"[CSCDataset] Generating {self.num_samples} samples for {self.split} split...")
        
        sample_idx = 0
        
        while len(self.signals) < self.num_samples:
            # Generate one signal
            signal, has_zero_drop = self.signal_generator.generate_signal()
            
            if has_zero_drop:
                # Create BOTH Case A and Case B with identical signal
                
                # Case A: Standard context -> Label 1 (anomaly)
                context_a = self.context_generator.get_context("A", idx=sample_idx)
                self.signals.append(signal)
                self.contexts.append(context_a)
                self.labels.append(1)  # Anomaly
                
                # Case B: Maintenance context -> Label 0 (normal)
                if len(self.signals) < self.num_samples:
                    context_b = self.context_generator.get_context("B", idx=sample_idx)
                    self.signals.append(signal)
                    self.contexts.append(context_b)
                    self.labels.append(0)  # Normal
            else:
                # Standard sample: use Case A context with label 0 (normal)
                context = self.context_generator.get_context("A", idx=sample_idx)
                self.signals.append(signal)
                self.contexts.append(context)
                self.labels.append(0)  # Normal (no conflict)
            
            sample_idx += 1
        
        # Trim to exact size
        self.signals = self.signals[:self.num_samples]
        self.contexts = self.contexts[:self.num_samples]
        self.labels = self.labels[:self.num_samples]
        
        # Convert to tensors
        self.signals = torch.FloatTensor(np.array(self.signals))  # [N, 128]
        self.labels = torch.LongTensor(np.array(self.labels))      # [N]
        
        # Count conflict samples
        conflict_count = sum(1 for i in range(0, len(self.signals), 2) 
                            if i+1 < len(self.signals) and 
                            (self.labels[i] == 1 and self.labels[i+1] == 0))
        
        print(f"[CSCDataset] ✓ Generated {len(self.signals)} samples")
        print(f"[CSCDataset]   - Conflict pairs: ~{conflict_count}")
        print(f"[CSCDataset]   - Label distribution: {self.labels.bincount().tolist()}")
    
    def __len__(self) -> int:
        return len(self.signals)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int]:
        """
        Get a single sample.
        
        Returns:
            signal: [signal_length] tensor
            context: Text string
            label: Binary label (0 or 1)
        """
        signal = self.signals[idx]          # [128]
        context = self.contexts[idx]        # str
        label = self.labels[idx].item()     # int
        
        return signal, context, label


class CSCDataLoaderCollator:
    """
    Custom collate function for DataLoader.
    Handles mixed batch of tensors and text strings.
    """
    
    def __call__(self, batch: List[Tuple[torch.Tensor, str, int]]) \
            -> Tuple[torch.Tensor, List[str], torch.Tensor]:
        """
        Collate batch of samples.
        
        Args:
            batch: List of (signal, context, label) tuples
        
        Returns:
            signals: [batch_size, signal_length]
            contexts: List of batch_size strings
            labels: [batch_size]
        """
        signals = []
        contexts = []
        labels = []
        
        for signal, context, label in batch:
            signals.append(signal)
            contexts.append(context)
            labels.append(label)
        
        signals = torch.stack(signals)           # [batch_size, signal_length]
        labels = torch.tensor(labels, dtype=torch.long)  # [batch_size]
        
        return signals, contexts, labels


def create_csc_dataloaders(
    config: CSCConfig,
    train_size: Optional[int] = None,
    val_size: Optional[int] = None,
    test_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test dataloaders for CSC experiments.
    
    Args:
        config: CSCConfig instance
        train_size: Override training set size (default: num_samples_total * train_ratio)
        val_size: Override validation set size
        test_size: Override test set size
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Determine split sizes
    total = config.num_samples_total
    
    train_n = train_size or int(total * config.train_ratio)
    val_n = val_size or int(total * config.val_ratio)
    test_n = test_size or int(total * config.test_ratio)
    
    print("\n" + "="*60)
    print("Creating CSC DataLoaders")
    print("="*60)
    print(f"Total samples: {total}")
    print(f"Train: {train_n} | Val: {val_n} | Test: {test_n}")
    
    # Create datasets
    train_dataset = CSCDataset(config, train_n, split="train", seed=config.seed)
    val_dataset = CSCDataset(config, val_n, split="val", seed=config.seed)
    test_dataset = CSCDataset(config, test_n, split="test", seed=config.seed)
    
    collator = CSCDataLoaderCollator()
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=config.shuffle_train,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        collate_fn=collator,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        collate_fn=collator,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,  # No shuffling for test
        pin_memory=config.pin_memory,
        collate_fn=collator,
    )
    
    print("="*60 + "\n")
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Demo: Create and inspect dataset
    from configs.csc_config import get_config_debug
    
    print("\n[DEMO] Testing CSC Dataset Generation...")
    config = get_config_debug()
    config.num_samples_total = 20
    
    train_loader, val_loader, test_loader = create_csc_dataloaders(config)
    
    print("\n[DEMO] Sampling from train_loader:")
    for batch_idx, (signals, contexts, labels) in enumerate(train_loader):
        if batch_idx > 0:
            break
        
        print(f"\nBatch {batch_idx}:")
        print(f"  Signals shape: {signals.shape}")
        print(f"  Contexts: {len(contexts)} strings")
        print(f"  Labels shape: {labels.shape}")
        
        for i in range(min(2, len(contexts))):
            print(f"\n  Sample {i}:")
            print(f"    Signal: {signals[i][:5].tolist()}... (truncated)")
            print(f"    Context: {contexts[i][:60]}...")
            print(f"    Label: {labels[i].item()} ({'Anomaly' if labels[i].item() == 1 else 'Normal'})")
    
    print("\n✓ Dataset generation complete!")
