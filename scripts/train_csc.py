"""
CSC Training Script: Complete 3-hour training pipeline for KAN head resolution
Author: Research Team

Usage:
    python train_csc.py --batch_size 512 --epochs 100 --log_every 100
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from datetime import datetime, timedelta
import os
import json
from pathlib import Path
from tqdm import tqdm
import warnings

from configs.csc_config import CSCConfig, get_config_96gb_research, get_config_debug
from scripts.csc_main import create_training_setup


class CSCTrainer:
    """Complete training orchestrator for CSC experiments."""
    
    def __init__(
        self,
        backbone,
        kan_head,
        train_loader,
        val_loader,
        test_loader,
        optimizer,
        config,
        device="cuda",
        checkpoint_dir="./checkpoints",
    ):
        self.backbone = backbone
        self.kan_head = kan_head
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Scheduler
        self.scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        
        # Tracking
        self.train_losses = []
        self.val_losses = []
        self.val_accs = []
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        # Timing
        self.start_time = None
        self.training_duration_target = config.training_duration_hours * 3600  # seconds
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.kan_head.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")
        
        for batch_idx, (signals, contexts, labels) in enumerate(pbar):
            signals = signals.to(self.device)
            labels = labels.to(self.device)
            
            # Forward through backbone (frozen)
            with torch.no_grad():
                latent = self.backbone(signals, contexts[0])
            
            # Forward through KAN head (trainable)
            logits = self.kan_head(latent)
            
            # Compute loss
            loss = self.criterion(logits, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.kan_head.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            avg_loss = total_loss / num_batches
            pbar.set_postfix({"loss": f"{avg_loss:.4f}"})
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Tuple[float, float]:
        """Validate on validation set."""
        self.kan_head.eval()
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]")
        
        for signals, contexts, labels in pbar:
            signals = signals.to(self.device)
            labels = labels.to(self.device)
            
            # Forward through backbone
            latent = self.backbone(signals, contexts[0])
            
            # Forward through KAN head
            logits = self.kan_head(latent)
            
            # Compute loss and accuracy
            loss = self.criterion(logits, labels)
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean()
            
            total_loss += loss.item()
            total_acc += acc.item()
            num_batches += 1
            
            pbar.set_postfix({"loss": f"{total_loss/num_batches:.4f}", 
                            "acc": f"{total_acc/num_batches:.4f}"})
        
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        
        return avg_loss, avg_acc
    
    @torch.no_grad()
    def evaluate_test(self) -> Tuple[float, float]:
        """Final evaluation on test set."""
        self.kan_head.eval()
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0
        
        print("\n[TEST] Evaluating on test set...")
        pbar = tqdm(self.test_loader, desc="Test Evaluation")
        
        for signals, contexts, labels in pbar:
            signals = signals.to(self.device)
            labels = labels.to(self.device)
            
            latent = self.backbone(signals, contexts[0])
            logits = self.kan_head(latent)
            
            loss = self.criterion(logits, labels)
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean()
            
            total_loss += loss.item()
            total_acc += acc.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        
        return avg_loss, avg_acc
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "kan_head_state": self.kan_head.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "config": self.config.to_dict(),
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_accs": self.val_accs,
        }
        
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best checkpoint: {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.kan_head.load_state_dict(checkpoint["kan_head_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        
        self.train_losses = checkpoint["train_losses"]
        self.val_losses = checkpoint["val_losses"]
        self.val_accs = checkpoint["val_accs"]
        
        print(f"✓ Loaded checkpoint from: {checkpoint_path}")
        return checkpoint["epoch"]
    
    def train(self, num_epochs: int, resume_from: str = None):
        """Main training loop."""
        self.start_time = datetime.now()
        start_epoch = 0
        
        if resume_from:
            start_epoch = self.load_checkpoint(resume_from) + 1
        
        print("\n" + "="*70)
        print(f"Starting CSC Training")
        print(f"Target duration: {self.config.training_duration_hours} hours")
        print(f"Target epochs: {num_epochs}")
        print("="*70 + "\n")
        
        for epoch in range(start_epoch, num_epochs):
            # Check time limit
            elapsed = (datetime.now() - self.start_time).total_seconds()
            if elapsed > self.training_duration_target:
                print(f"\n⏱️  3-hour training window exceeded. Stopping.")
                break
            
            time_remaining = self.training_duration_target - elapsed
            print(f"\n[Epoch {epoch+1}/{num_epochs}] "
                  f"Time remaining: {timedelta(seconds=int(time_remaining))}")
            
            # Train
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_acc = self.validate(epoch)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            # Step scheduler
            self.scheduler.step()
            
            # Logging
            print(f"[Epoch {epoch+1}] "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc:.4f}")
            
            # Save checkpoint
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
            
            if (epoch + 1) % self.config.save_checkpoint_every_n_steps == 0 or is_best:
                self.save_checkpoint(epoch, is_best=is_best)
        
        print("\n" + "="*70)
        print(f"Training Complete!")
        print(f"Best Val Acc: {self.best_val_acc:.4f} (Epoch {self.best_epoch+1})")
        print("="*70)
        
        # Final test evaluation
        test_loss, test_acc = self.evaluate_test()
        print(f"\n[TEST] Loss: {test_loss:.4f} | Acc: {test_acc:.4f}")
        
        return {
            "best_val_acc": self.best_val_acc,
            "test_acc": test_acc,
            "test_loss": test_loss,
        }


def main():
    parser = argparse.ArgumentParser(description="CSC Training Script")
    
    parser.add_argument("--config", type=str, default="96gb", 
                       choices=["96gb", "24gb", "debug"],
                       help="Configuration preset")
    parser.add_argument("--batch_size", type=int, default=None,
                       help="Override batch size")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda",
                       choices=["cuda", "cpu"],
                       help="Device to use")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints",
                       help="Directory for checkpoints")
    parser.add_argument("--resume_from", type=str, default=None,
                       help="Resume training from checkpoint")
    parser.add_argument("--no_wandb", action="store_true",
                       help="Disable Weights & Biases logging")
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config == "96gb":
        config = get_config_96gb_research()
    elif args.config == "24gb":
        from configs.csc_config import get_config_24gb_consumer
        config = get_config_24gb_consumer()
    else:
        config = get_config_debug()
    
    # Override batch size if specified
    if args.batch_size:
        config.batch_size = args.batch_size
    
    # Override learning rate
    config.learning_rate = args.lr
    
    # Create training setup
    backbone, kan_head, train_loader, val_loader, test_loader, optimizer, config = \
        create_training_setup(config=config, device=args.device)
    
    # Create trainer
    trainer = CSCTrainer(
        backbone=backbone,
        kan_head=kan_head,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        config=config,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )
    
    # Train
    results = trainer.train(
        num_epochs=args.epochs,
        resume_from=args.resume_from,
    )
    
    # Print results
    print(f"\nFinal Results:")
    print(f"  Best Val Acc: {results['best_val_acc']:.4f}")
    print(f"  Test Acc: {results['test_acc']:.4f}")
    print(f"  Test Loss: {results['test_loss']:.4f}")


if __name__ == "__main__":
    main()
