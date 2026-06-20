import torch
from torch import nn


class RMSNorm(torch.nn.Module):
    """
    Root Mean Square Normalization (RMSNorm) module.

    This module normalizes the input tensor based solely on the root mean square of its elements, 
    omitting the mean-centering operation characteristic of standard Layer Normalization. 
    This structural simplification significantly reduces the computational overhead (by approximately 37.5%) 
    while preserving representational capacity and training stability.

    Args:
        dim (int): The dimensionality of the input feature space.
        eps (float): A small stabilization constant added to the denominator to prevent division by zero.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes the scale-invariant representation via reciprocal square root.
        
        Args:
            x (torch.Tensor): The input tensor representation.
            
        Returns:
            torch.Tensor: The variance-normalized tensor.
        """
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Executes the normalization transform and applies the learned affine scaling parameter.
        
        The internal representation is temporarily cast to standard precision (float32) 
        during the scaling operation to maintain numerical stability.

        Args:
            x (torch.Tensor): The input sequence embeddings.

        Returns:
            torch.Tensor: The normalized and scaled representations.
        """
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
