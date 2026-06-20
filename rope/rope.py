from typing import Tuple
import torch


def precompute_freqs_cis(dim: int, end: int, theta: float) -> torch.Tensor:
    """
    Precomputes the inverse frequency vectors and maps them into the complex domain 
    for Rotary Positional Encoding (RoPE) modulation.

    The continuous rotation angles are calculated as the outer product of the 
    absolute position indices and the dimension-specific exponential decay factors.

    Args:
        dim (int): The feature dimensionality of the representation subspace. Must be strictly even.
        end (int): The maximum sequence length or discrete positional span.
        theta (float): The base spectral parameter defining the decay rate across dimensions.

    Returns:
        torch.Tensor: A complex-valued tensor of dimensions (end, dim // 2) containing 
        the unrolled rotation frequencies on the unit circle.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].float() / dim))

    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Projects the sequence queries and keys into the complex domain to apply 
    multiplicative positional rotation, preserving relative distance invariances.

    Args:
        xq (torch.Tensor): The continuous query representation tensor. Expected shape: (seq_len, batch_size, dim).
        xk (torch.Tensor): The continuous key representation tensor. Expected shape: (seq_len, batch_size, dim).
        freqs_cis (torch.Tensor): The pre-evaluated complex domain rotation variables. Expected shape: (seq_len, dim // 2).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The rotationally-encoded query and key matrices mapped back to the real domain.
    """
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    freqs_cis = freqs_cis[:, None, :]

    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)
