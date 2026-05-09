"""
KAN Layers: B-Spline and FastKAN implementations
Author: Research Team
Purpose: Differentiable Kolmogorov-Arnold Network basis functions with bf16 support
Reference: Kolmogorov-Arnold Networks (KAN) - Neural Operator Learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
from configs.csc_config import CSCConfig


class BSplineBasis(nn.Module):
    """
    B-Spline basis layer with configurable grid resolution.
    
    Key Features:
    - Uniform grid of control points (splines)
    - Differentiable B-spline basis computation
    - Compatible with bf16 mixed precision
    - Grid resolution configurable via CSCConfig
    
    Mathematical Foundation:
    B_i^k(x) = (x - t_i)/(t_{i+k} - t_i) * B_i^{k-1}(x) 
             + (t_{i+k+1} - x)/(t_{i+k+1} - t_{i+1}) * B_{i+1}^{k-1}(x)
    
    where B_i^0(x) = 1 if x in [t_i, t_{i+1}), 0 otherwise
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        grid_resolution: int = 5,
        spline_order: int = 3,
        config: Optional[CSCConfig] = None,
    ):
        """
        Initialize B-Spline basis layer.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension
            grid_resolution: Number of grid intervals (default: 5 for quick experiments)
            spline_order: Order of B-spline (default: 3 for cubic)
            config: CSCConfig for grid resolution override
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.grid_resolution = grid_resolution
        self.spline_order = spline_order
        
        # Override grid resolution from config if available
        if config is not None and hasattr(config, 'kan_grid_resolution'):
            self.grid_resolution = config.kan_grid_resolution
        
        # Total number of basis functions
        self.num_bases = self.grid_resolution + self.spline_order
        
        # Basis coefficients: [input_dim, output_dim, num_bases]
        self.coefficients = nn.Parameter(
            torch.randn(input_dim, output_dim, self.num_bases) * 0.1
        )
        
        # Grid knots: normalized to [-1, 1] for numerical stability
        self.register_buffer(
            'grid',
            torch.linspace(-1, 1, self.grid_resolution + 1)
        )
        
        print(f"[BSplineBasis] Input: {input_dim}, Output: {output_dim}")
        print(f"  Grid resolution: {grid_resolution}, Spline order: {spline_order}")
        print(f"  Total basis functions: {self.num_bases}")
    
    def compute_basis(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B-spline basis values for input x.
        
        Args:
            x: [batch_size, input_dim] or [batch_size, 1, input_dim]
        
        Returns:
            basis: [batch_size, input_dim, num_bases]
        """
        # Normalize x to [-1, 1]
        x_norm = torch.tanh(x)  # Smooth normalization to [-1, 1]
        
        batch_size = x_norm.shape[0]
        device = x_norm.device
        
        # Initialize basis: [batch_size, input_dim, num_bases]
        basis = torch.zeros(
            batch_size, self.input_dim, self.num_bases,
            dtype=x_norm.dtype, device=device
        )
        
        # For each input dimension
        for d in range(self.input_dim):
            x_d = x_norm[:, d]  # [batch_size]
            
            # Compute B-spline bases recursively
            # Start with 0-th order (piecewise constant)
            B = torch.zeros(
                batch_size, self.grid_resolution + self.spline_order + 1,
                dtype=x_norm.dtype, device=device
            )
            
            # 0-th order basis
            for i in range(self.grid_resolution + self.spline_order):
                left = (x_d >= self.grid[min(i, self.grid_resolution)]) if i < len(self.grid) else False
                right = (x_d < self.grid[min(i + 1, self.grid_resolution)]) if i + 1 < len(self.grid) else False
                B[:, i] = (left & right).float()
            
            # Higher order bases (Cox-de Boor recursion)
            for order in range(1, self.spline_order + 1):
                B_new = torch.zeros_like(B)
                for i in range(self.num_bases - order + 1):
                    # Linear interpolation between lower-order bases
                    denom_left = (self.grid[min(i + order, self.grid_resolution)] - 
                                  self.grid[min(i, self.grid_resolution)]) + 1e-8
                    denom_right = (self.grid[min(i + order + 1, self.grid_resolution)] - 
                                   self.grid[min(i + 1, self.grid_resolution)]) + 1e-8
                    
                    left_term = ((x_d - self.grid[min(i, self.grid_resolution)]) / denom_left) * B[:, i]
                    right_term = ((self.grid[min(i + order + 1, self.grid_resolution)] - x_d) / denom_right) * B[:, i + 1]
                    B_new[:, i] = left_term + right_term
                
                B = B_new
            
            basis[:, d, :] = B[:, :self.num_bases]
        
        return basis  # [batch_size, input_dim, num_bases]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Apply B-spline basis transformation.
        
        Args:
            x: [batch_size, input_dim]
        
        Returns:
            output: [batch_size, output_dim]
        
        Computation:
        f(x) = sum_{i=0}^{n} c_i B_i(x)
        """
        batch_size = x.shape[0]
        
        # Compute basis functions
        basis = self.compute_basis(x)  # [batch_size, input_dim, num_bases]
        
        # Expand dimensions for broadcasting
        # basis: [batch_size, input_dim, 1, num_bases]
        # coefficients: [1, input_dim, output_dim, num_bases]
        basis_expanded = basis.unsqueeze(2)  # [batch_size, input_dim, 1, num_bases]
        coeffs_expanded = self.coefficients.unsqueeze(0)  # [1, input_dim, output_dim, num_bases]
        
        # Weighted sum: basis * coefficients -> [batch_size, input_dim, output_dim, num_bases]
        weighted = basis_expanded * coeffs_expanded
        
        # Sum over basis functions: [batch_size, input_dim, output_dim]
        output = weighted.sum(dim=-1)
        
        # Sum over input dimensions and transpose to get [batch_size, output_dim]
        output = output.sum(dim=1)
        
        return output


class FastKAN(nn.Module):
    """
    FastKAN: Efficient KAN layer optimized for 96GB environments.
    
    Key Improvements:
    - Simplified basis computation (fewer grid points)
    - Direct coefficient learning without intermediate matrices
    - Compatible with bf16 mixed precision training
    - Minimal memory overhead (~1-2% of model size)
    
    The FastKAN layer uses learned basis functions to create
    a non-linear transformation while remaining differentiable.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        grid_resolution: int = 5,
        config: Optional[CSCConfig] = None,
    ):
        """
        Initialize FastKAN layer.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension
            grid_resolution: Number of grid intervals
            config: CSCConfig for parameters
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.grid_resolution = grid_resolution
        
        # Override from config if available
        if config is not None and hasattr(config, 'kan_grid_resolution'):
            self.grid_resolution = config.kan_grid_resolution
        
        # FastKAN uses simpler basis: grid-based piecewise functions
        self.num_bases = self.grid_resolution + 1
        
        # Learnable coefficients for each input-output pair
        self.coefficients = nn.Parameter(
            torch.randn(input_dim, output_dim, self.num_bases) * 0.1
        )
        
        # Linear scaling parameters (for residual connection)
        self.linear_weights = nn.Parameter(
            torch.randn(input_dim, output_dim) * 0.1
        )
        
        print(f"[FastKAN] Input: {input_dim}, Output: {output_dim}")
        print(f"  Grid resolution: {grid_resolution}, Basis functions: {self.num_bases}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply FastKAN transformation.
        
        Args:
            x: [batch_size, input_dim]
        
        Returns:
            output: [batch_size, output_dim]
        
        Design Rationale:
        - Linear term allows quick convergence to linear solutions
        - Non-linear term captures residual patterns
        - Numerically stable for bf16 mixed precision
        """
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype
        
        # Linear residual connection
        linear_output = torch.matmul(x, self.linear_weights)  # [batch_size, output_dim]
        
        # Non-linear KAN term: piecewise basis functions
        # Normalize x to [0, 1] for grid indexing
        x_norm = torch.sigmoid(x)  # [batch_size, input_dim]
        
        # Compute grid indices: [batch_size, input_dim]
        grid_idx = (x_norm * (self.num_bases - 1)).long()
        grid_idx = torch.clamp(grid_idx, 0, self.num_bases - 1)
        
        # Create one-hot encoding of grid positions [batch_size, input_dim, num_bases]
        grid_basis = torch.zeros(
            batch_size, self.input_dim, self.num_bases,
            dtype=dtype, device=device
        )
        
        # Use scatter to create basis functions
        for b in range(batch_size):
            for d in range(self.input_dim):
                grid_basis[b, d, grid_idx[b, d]] = 1.0
        
        # Apply coefficients: [batch_size, input_dim, num_bases] @ [input_dim, output_dim, num_bases]
        # Result: [batch_size, output_dim]
        kan_output = torch.einsum('bdn,don->bo', grid_basis, self.coefficients)
        
        # Combine linear and non-linear terms
        output = linear_output + kan_output
        
        return output


class KANLayer(nn.Module):
    """
    Unified KAN Layer: wrapper that selects B-Spline or FastKAN.
    
    This provides a flexible interface for choosing KAN implementation
    based on performance requirements and precision constraints.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kan_type: str = "fast",
        grid_resolution: int = 5,
        config: Optional[CSCConfig] = None,
    ):
        """
        Initialize KAN layer.
        
        Args:
            input_dim: Input dimension
            output_dim: Output dimension
            kan_type: "fast" (FastKAN) or "bspline" (B-Spline)
            grid_resolution: Number of grid intervals
            config: CSCConfig instance
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.kan_type = kan_type.lower()
        
        if self.kan_type == "fast":
            self.kan = FastKAN(input_dim, output_dim, grid_resolution, config)
        elif self.kan_type == "bspline":
            self.kan = BSplineBasis(input_dim, output_dim, grid_resolution, config=config)
        else:
            raise ValueError(f"Unknown KAN type: {kan_type}")
        
        print(f"[KANLayer] Using {self.kan_type.upper()} backend")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through KAN layer.
        
        Args:
            x: [batch_size, input_dim]
        
        Returns:
            output: [batch_size, output_dim]
        """
        return self.kan(x)
