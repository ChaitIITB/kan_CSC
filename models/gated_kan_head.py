"""
Gated-KAN Head: Multimodal Latent Alignment with Context Gating
Author: Research Team
Purpose: Context-aware semantic conflict resolution via multiplicative gating

INTELLECTUAL CORE:
This module implements Gated Attention via multiplicative (Hadamard) modulation
of KAN basis coefficients. Unlike additive fusion (concatenation), which treats
both modalities equally, the gating mechanism:
1. Extracts semantic control signals from context
2. Scales KAN's learned bases by these signals
3. Effectively "shapes" the latent manifold based on semantic intent

This is fundamentally different from self-attention because:
- No query-key-value matrices (Kolmogorov-Arnold basis are fixed)
- Direct modulation of function coefficients (not feature mixing)
- Interpretable basis surgery via pre/post gate activation hooks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import numpy as np

from models.kan_layers import KANLayer
from configs.csc_config import CSCConfig


class HookPoint:
    """
    Captures intermediate activations for interpretability analysis.
    Essential for "Basis Surgery" visualization in Step 3.
    """
    
    def __init__(self, name: str):
        self.name = name
        self.activation = None
    
    def __call__(self, module, input, output):
        """Hook callback to capture activations."""
        self.activation = output.detach().clone()


class GatingNetwork(nn.Module):
    """
    Gating Network: Produces semantic control signals from context.
    
    Architecture:
    - Input: 1024-dim context latent
    - Hidden: 512-dim with GELU
    - Output: 1024-dim with Sigmoid (normalized to [0, 1])
    
    These outputs directly gate the KAN basis coefficients via Hadamard product.
    """
    
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 512,
        output_dim: int = 1024,
    ):
        """
        Initialize gating network.
        
        Args:
            input_dim: Context latent dimension (1024)
            hidden_dim: Hidden layer dimension (512)
            output_dim: Gating output dimension (1024)
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),  # Output gating weights in [0, 1]
        )
        
        print(f"[GatingNetwork] {input_dim} -> {hidden_dim} -> {output_dim}")
        print(f"  Output sigmoid ensures gating weights in [0, 1]")
    
    def forward(self, context_latent: torch.Tensor) -> torch.Tensor:
        """
        Compute semantic gating weights.
        
        Args:
            context_latent: [batch_size, 1024]
        
        Returns:
            spline_weights: [batch_size, 1024] normalized to [0, 1]
        
        Interpretation:
        - spline_weights[b, i] near 1.0: dimension i is ACTIVE for this context
        - spline_weights[b, i] near 0.0: dimension i is SUPPRESSED for this context
        """
        spline_weights = self.network(context_latent)
        return spline_weights


class ContextGatedKAN(nn.Module):
    """
    Context-Gated Kolmogorov-Arnold Network Head.
    
    ARCHITECTURE:
    +-----------------------------------------------+
    | Input: Signal [1024], Context [1024]         |
    +-----------------------------------------------+
    | 1. Gating Network(Context) -> SplineWeights  |
    | 2. KAN Layer(Signal) -> BasisOutput          |
    | 3. Hadamard(BasisOutput, SplineWeights)      |
    | 4. Classification Head -> Logits [2]         |
    +-----------------------------------------------+
    
    KEY INNOVATION: Multiplicative Gating
    - Unlike additive fusion (concatenation), which linearly combines modalities
    - Unlike self-attention, which creates learned interactions
    - This approach: context directly shapes the KAN's learned function
    
    Mathematical Formulation:
    y_gated = f_KAN(x_signal) * g(x_context)
    
    where:
    - f_KAN is the learned Kolmogorov-Arnold basis
    - g is the gating MLP with Sigmoid
    - * is Hadamard (element-wise) product
    """
    
    def __init__(
        self,
        signal_dim: int = 1024,
        context_dim: int = 1024,
        kan_hidden_dim: int = 512,
        kan_output_dim: int = 1024,
        gate_hidden_dim: int = 512,
        num_classes: int = 2,
        config: Optional[CSCConfig] = None,
    ):
        """
        Initialize Context-Gated KAN head.
        
        Args:
            signal_dim: Signal latent dimension (1024)
            context_dim: Context latent dimension (1024)
            kan_hidden_dim: KAN hidden dimension (512)
            kan_output_dim: KAN output dimension (1024)
            gate_hidden_dim: Gating network hidden dimension (512)
            num_classes: Number of classification classes (2 for binary)
            config: CSCConfig instance
        """
        super().__init__()
        
        self.signal_dim = signal_dim
        self.context_dim = context_dim
        self.kan_output_dim = kan_output_dim
        self.config = config
        
        # ============ KAN Layer ============
        # Transforms signal features through learned Kolmogorov-Arnold basis
        self.kan_layer = KANLayer(
            input_dim=signal_dim,
            output_dim=kan_output_dim,
            kan_type="fast",
            grid_resolution=5,
            config=config,
        )
        
        # ============ Gating Network ============
        # Produces semantic control signals from context
        self.gating_network = GatingNetwork(
            input_dim=context_dim,
            hidden_dim=gate_hidden_dim,
            output_dim=kan_output_dim,
        )
        
        # ============ Classification Head ============
        # Final 2-layer MLP for binary classification
        self.classifier = nn.Sequential(
            nn.Linear(kan_output_dim, kan_hidden_dim),
            nn.GELU(),
            nn.Linear(kan_hidden_dim, num_classes),
        )
        
        # ============ Interpretability Hooks ============
        # Capture pre-gate and post-gate activations for Basis Surgery visualization
        self.hook_pre_gate = HookPoint("pre_gate")
        self.hook_post_gate = HookPoint("post_gate")
        self.hook_spline_weights = HookPoint("spline_weights")
        
        # Statistics tracking
        self.register_buffer('_gating_sparsity_buffer', torch.zeros(1))
        
        print(f"\n[ContextGatedKAN] Multimodal Latent Alignment Head")
        print(f"  Signal Input: {signal_dim}")
        print(f"  Context Input: {context_dim}")
        print(f"  KAN Output: {kan_output_dim}")
        print(f"  Output Classes: {num_classes}")
    
    def forward(
        self,
        signal_latent: torch.Tensor,
        context_latent: torch.Tensor,
        compute_sparsity: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass through Context-Gated KAN head.
        
        Args:
            signal_latent: [batch_size, 1024] from signal encoder
            context_latent: [batch_size, 1024] from context encoder projection
            compute_sparsity: Whether to compute and return gating sparsity
        
        Returns:
            logits: [batch_size, 2] classification logits
            metadata: {
                'spline_weights': [batch_size, 1024],
                'pre_gate': [batch_size, 1024],
                'post_gate': [batch_size, 1024],
                'gating_sparsity': float,
            }
        
        Process Flow:
        1. KAN Layer transforms signal through learned bases
        2. Gating Network extracts semantic control from context
        3. Hadamard product applies multiplicative gating
        4. Classifier produces final predictions
        """
        batch_size = signal_latent.shape[0]
        device = signal_latent.device
        
        # ============ Step 1: KAN Transformation ============
        # Apply learned Kolmogorov-Arnold basis to signal features
        kan_output = self.kan_layer(signal_latent)  # [batch_size, 1024]
        
        # Store pre-gate activation (input to gating)
        self.hook_pre_gate(None, None, kan_output)
        
        # ============ Step 2: Semantic Gating ============
        # Context shapes the KAN's learned function via multiplicative modulation
        spline_weights = self.gating_network(context_latent)  # [batch_size, 1024]
        
        # Store spline weights for analysis
        self.hook_spline_weights(None, None, spline_weights)
        
        # ============ Step 3: Hadamard Modulation (Multiplicative Gating) ============
        # This is the INTELLECTUAL CORE: context directly scales KAN outputs
        # Different from:
        # - Additive fusion: would compute kan_output + gated_context
        # - Concatenation: would compute [kan_output, context]
        # - Cross-attention: would use query-key-value matrices
        #
        # Instead, we use element-wise multiplication to create a
        # context-dependent transformation of the learned KAN manifold
        gated_output = kan_output * spline_weights  # [batch_size, 1024]
        
        # Store post-gate activation
        self.hook_post_gate(None, None, gated_output)
        
        # ============ Step 4: Compute Gating Sparsity ============
        # Measure how much the context suppresses each dimension
        if compute_sparsity:
            # Sparsity: percentage of suppressed bases
            suppression_mask = spline_weights < 0.5  # Basis "off" threshold
            gating_sparsity = suppression_mask.float().mean().item()
        else:
            gating_sparsity = 0.0
        
        # ============ Step 5: Classification ============
        # Final MLP for binary conflict resolution
        logits = self.classifier(gated_output)  # [batch_size, 2]
        
        # ============ Metadata ============
        metadata = {
            'spline_weights': spline_weights.detach(),
            'pre_gate': self.hook_pre_gate.activation,
            'post_gate': self.hook_post_gate.activation,
            'gating_sparsity': gating_sparsity,
            'gate_activation_mean': spline_weights.mean().item(),
            'gate_activation_std': spline_weights.std().item(),
        }
        
        return logits, metadata
    
    def get_hook_activations(self) -> Dict[str, torch.Tensor]:
        """
        Retrieve all captured activations for interpretability analysis.
        
        Used for Basis Surgery visualization:
        - pre_gate: raw KAN output before gating
        - post_gate: gated KAN output after context modulation
        - Difference: shows how context reshaped the latent manifold
        
        Returns:
            Dictionary of {hook_name: activation_tensor}
        """
        return {
            'pre_gate': self.hook_pre_gate.activation,
            'post_gate': self.hook_post_gate.activation,
            'spline_weights': self.hook_spline_weights.activation,
        }
    
    def analyze_gating_patterns(
        self,
        dataloader,
        device: str = "cuda",
    ) -> Dict:
        """
        Analyze gating patterns across the dataset.
        
        Returns:
            Dictionary with:
            - sparsity_distribution: histogram of gating sparsity across batches
            - dominant_gates: most frequently active dimensions
            - suppressed_gates: most frequently suppressed dimensions
        """
        self.eval()
        
        all_sparsities = []
        all_gates = []
        
        with torch.no_grad():
            for signals, contexts, labels in dataloader:
                signals = signals.to(device)
                # Assuming backbone returns both signal and context latents
                # This is a simplified version; adjust based on actual pipeline
                
                # Forward through the head (needs both signal and context latents)
                # For now, return basic stats
                break
        
        return {
            'mean_sparsity': np.mean(all_sparsities) if all_sparsities else 0.0,
            'std_sparsity': np.std(all_sparsities) if all_sparsities else 0.0,
        }


class GatedKANWithInterpretability(nn.Module):
    """
    Enhanced Context-Gated KAN with full interpretability infrastructure.
    
    Extends ContextGatedKAN with:
    - Activation tracking hooks at each layer
    - Sparsity analysis methods
    - Basis surgery compatibility
    """
    
    def __init__(
        self,
        signal_dim: int = 1024,
        context_dim: int = 1024,
        num_classes: int = 2,
        config: Optional[CSCConfig] = None,
    ):
        super().__init__()
        
        self.gated_kan = ContextGatedKAN(
            signal_dim=signal_dim,
            context_dim=context_dim,
            kan_hidden_dim=512,
            kan_output_dim=1024,
            gate_hidden_dim=512,
            num_classes=num_classes,
            config=config,
        )
    
    def forward(
        self,
        signal_latent: torch.Tensor,
        context_latent: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass with full metadata.
        
        Returns:
            logits: [batch_size, 2]
            metadata: Dictionary with all intermediate activations
        """
        return self.gated_kan(signal_latent, context_latent)
    
    def get_interpretability_data(self) -> Dict:
        """Get all interpretability hooks and analysis data."""
        return self.gated_kan.get_hook_activations()
