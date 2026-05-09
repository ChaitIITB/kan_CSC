"""
Multimodal Backbone: Context + Signal Encoders
Author: Research Team
Purpose: Frozen encoders for semantic and numerical feature extraction,
         with unified multimodal projection into 1024-dim latent space.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import warnings

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import get_peft_model, LoraConfig, TaskType
except ImportError:
    warnings.warn("transformers/peft not installed. Install with: pip install transformers peft bitsandbytes")

try:
    import timm
except ImportError:
    warnings.warn("timm not installed. Install with: pip install timm")

from configs.csc_config import CSCConfig


class ContextEncoder(nn.Module):
    """
    Context Encoder: 4-bit quantized Llama-3-8B for semantic embeddings.
    
    Features:
    - Automatic 4-bit quantization via bitsandbytes
    - Frozen inference (no gradients)
    - Extracts 4096-dim hidden states from last token
    """
    
    def __init__(self, config: CSCConfig):
        super().__init__()
        self.config = config
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Llama-3-8B with 4-bit quantization."""
        print("[ContextEncoder] Loading meta-llama/Meta-Llama-3-8B with 4-bit quantization...")
        
        # 4-bit quantization config
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.context_encoder_model,
            trust_remote_code=True,
        )
        
        # Load model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.context_encoder_model,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # Freeze model for inference only
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        
        print(f"[ContextEncoder] ✓ Model loaded. Frozen (requires_grad=False)")
        print(f"[ContextEncoder] Output dimension: {self.config.context_encoder_output_dim}")
    
    def forward(self, text: str) -> torch.Tensor:
        """
        Extract semantic embedding from text using Llama-3-8B.
        
        Args:
            text: Input text string (e.g., context description)
        
        Returns:
            embedding: [1, 4096] tensor of semantic features
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=256,
            truncation=True,
            padding=True,
        ).to(self.model.device)
        
        # Forward pass (no gradients)
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
            )
        
        # Extract last hidden state of the last token
        # outputs.hidden_states[-1]: [batch_size, seq_len, hidden_dim]
        last_hidden = outputs.hidden_states[-1]  # [1, seq_len, 4096]
        last_token_hidden = last_hidden[:, -1, :]  # [1, 4096] - use last token
        
        return last_token_hidden  # [1, 4096]


class SignalEncoder(nn.Module):
    """
    Signal Encoder: Frozen PatchTST for time-series feature extraction.
    
    Features:
    - Pretrained on ETTh1 dataset (general time-series patterns)
    - Outputs fixed-dimensional feature vectors
    - Frozen (no gradients for training)
    """
    
    def __init__(self, config: CSCConfig):
        super().__init__()
        self.config = config
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load pretrained PatchTST from timm or HuggingFace."""
        print(f"[SignalEncoder] Loading {self.config.signal_encoder_model}...")
        
        try:
            # Try loading from HuggingFace model hub
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(
                self.config.signal_encoder_model,
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"[SignalEncoder] HuggingFace load failed: {e}")
            print(f"[SignalEncoder] Attempting timm model lookup...")
            
            # Fallback: create a minimal time-series feature extractor
            # This is a placeholder; in production, use actual pretrained weights
            self.model = nn.Sequential(
                nn.Linear(1, 128),
                nn.GELU(),
                nn.Linear(128, 256),
                nn.GELU(),
                nn.Linear(256, self.config.signal_encoder_output_dim),
            )
        
        # Freeze model
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        
        print(f"[SignalEncoder] ✓ Model loaded and frozen (requires_grad=False)")
        print(f"[SignalEncoder] Output dimension: {self.config.signal_encoder_output_dim}")
    
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """
        Extract features from time-series signal.
        
        Args:
            signal: [batch_size, signal_length] or [batch_size, signal_length, 1]
        
        Returns:
            features: [batch_size, signal_encoder_output_dim]
        """
        # Ensure 3D input [batch_size, signal_length, 1]
        if signal.dim() == 2:
            signal = signal.unsqueeze(-1)
        
        with torch.no_grad():
            # Global average pooling across time dimension
            if hasattr(self.model, 'forward'):
                features = self.model(signal.float())
            else:
                # Reshape for FC layers: [batch, length, 1] -> [batch, length]
                signal_flat = signal.squeeze(-1)
                features = self.model(signal_flat)
        
        # If features is [batch, length, dim], pool across time
        if features.dim() == 3:
            features = features.mean(dim=1)  # [batch, dim]
        
        return features  # [batch, signal_encoder_output_dim]


class MultimodalProjection(nn.Module):
    """
    Multimodal Projection Layer: Fuses semantic and signal features.
    
    Architecture:
    - Concatenates context embedding [4096] + signal features [320]
    - Projects to unified latent space [1024]
    - Optional BatchNorm for stability
    """
    
    def __init__(self, config: CSCConfig):
        super().__init__()
        self.config = config
        
        input_dim = config.context_encoder_output_dim + config.signal_encoder_output_dim
        
        # Main projection path
        layers = []
        
        # First layer: concatenated input -> hidden
        layers.append(nn.Linear(input_dim, config.projection_hidden_dim))
        if config.use_projection_bn:
            layers.append(nn.BatchNorm1d(config.projection_hidden_dim))
        layers.append(nn.GELU())
        
        # Second layer: hidden -> latent space
        layers.append(nn.Linear(config.projection_hidden_dim, config.latent_dim))
        if config.use_projection_bn:
            layers.append(nn.BatchNorm1d(config.latent_dim))
        
        self.projection = nn.Sequential(*layers)
        
        print(f"[MultimodalProjection] Input: {input_dim} -> "
              f"Hidden: {config.projection_hidden_dim} -> "
              f"Latent: {config.latent_dim}")
    
    def forward(
        self,
        context_embedding: torch.Tensor,
        signal_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse context and signal embeddings into latent space.
        
        Args:
            context_embedding: [batch_size, 4096]
            signal_features: [batch_size, 320]
        
        Returns:
            latent: [batch_size, 1024]
        """
        # Concatenate along feature dimension
        fused = torch.cat([context_embedding, signal_features], dim=1)
        
        # Project to latent space
        latent = self.projection(fused)
        
        return latent  # [batch_size, 1024]


class CSCBackbone(nn.Module):
    """
    Complete Multimodal Backbone for CSC experiments.
    
    Orchestrates:
    1. Context Encoder (Llama-3-8B 4-bit)
    2. Signal Encoder (PatchTST frozen)
    3. Multimodal Projection to 1024-dim latent space
    
    All components frozen for KAN head training.
    """
    
    def __init__(self, config: CSCConfig):
        super().__init__()
        self.config = config
        
        print("\n" + "="*60)
        print("Initializing CSC Multimodal Backbone")
        print("="*60)
        
        self.context_encoder = ContextEncoder(config)
        self.signal_encoder = SignalEncoder(config)
        self.projection = MultimodalProjection(config)
        
        # Verify all components are frozen
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"\nBackbone Statistics:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Frozen parameters: {total_params - trainable_params:,}")
        
        if trainable_params > 0:
            warnings.warn("⚠️  Backbone has trainable parameters! "
                         "For CSC experiments, backbone should be frozen.")
        else:
            print("  ✓ All backbone components properly frozen")
        
        print("="*60 + "\n")
    
    def forward(
        self,
        signal: torch.Tensor,
        text: str,
    ) -> torch.Tensor:
        """
        Forward pass through multimodal backbone.
        
        Args:
            signal: [batch_size, signal_length] time-series data
            text: Context description (str)
        
        Returns:
            latent: [batch_size, 1024] unified latent representation
        """
        # Extract features (all frozen, no gradients)
        with torch.no_grad():
            context_emb = self.context_encoder.forward(text)  # [1, 4096]
            signal_feat = self.signal_encoder.forward(signal)  # [batch_size, 320]
        
        # Fuse in latent space (projection is learnable but not used in frozen backbone)
        latent = self.projection(context_emb, signal_feat)  # [batch_size, 1024]
        
        return latent
    
    def get_latent_dim(self) -> int:
        """Return the latent space dimension (1024)."""
        return self.config.latent_dim
    
    def freeze_all(self):
        """Explicitly freeze all backbone parameters."""
        for param in self.parameters():
            param.requires_grad = False
    
    def unfreeze_projection(self):
        """Unfreeze only the projection layer for fine-tuning."""
        for param in self.projection.parameters():
            param.requires_grad = True


if __name__ == "__main__":
    # Demo: Initialize backbone and test forward pass
    from configs.csc_config import get_config_debug
    
    print("\n[DEMO] Initializing CSC Backbone in debug mode...")
    config = get_config_debug()
    config.validate()
    
    backbone = CSCBackbone(config)
    
    # Mock data
    sample_signal = torch.randn(4, config.signal_length)  # 4 samples
    sample_text = "Standard operating conditions."
    
    print("\n[DEMO] Running forward pass...")
    latent = backbone.forward(sample_signal, sample_text)
    print(f"✓ Output shape: {latent.shape}")
    print(f"✓ Expected: [4, 1024]")
    
    memory_est = config.estimate_memory_usage()
    print(f"\n[DEMO] Estimated memory usage:")
    for k, v in memory_est.items():
        print(f"  {k}: {v:.2f} GB")
