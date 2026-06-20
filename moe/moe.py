import dataclasses
from typing import List

import torch
import torch.nn.functional as F
from simple_parsing.helpers import Serializable
from torch import nn


@dataclasses.dataclass
class MoeArgs(Serializable):
    """
    Configuration parameters for the Mixture of Experts (MoE) architectural layer.

    Attributes:
        num_experts (int): The total cardinality of the expert pool within the MoE layer.
        num_experts_per_tok (int): The routing constant dictating the number of experts 
            to which a single input token representation is conditionally routed.
    """
    num_experts: int
    num_experts_per_tok: int


class MoeLayer(nn.Module):
    """
    A Mixture of Experts (MoE) layer implementing sparse conditional computation.

    This module executes a top-k routing mechanism wherein each sequence token representation 
    is distributed to a dynamic subset of expert sub-networks. The aggregated output is derived 
    from a weighted summation of the selected experts' outputs, modulated by the gating network probabilities.

    Args:
        experts (List[nn.Module]): A collection of expert networks (e.g., non-linear feed-forward modules).
        gate (nn.Module): The linear gating projection responsible for outputting selection logits.
        moe_args (MoeArgs): The configuration schema governing the routing behavior.
    """

    def __init__(self, experts: List[nn.Module], gate: nn.Module, moe_args: MoeArgs):
        super().__init__()
        assert len(experts) > 0, "The expert pool cardinality must be strictly positive."

        self.experts = nn.ModuleList(experts)
        self.gate = gate
        self.args = moe_args

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Executes the forward transformation of the MoE sparse routing layer.

        Args:
            inputs (torch.Tensor): The continuous token representations of shape (batch_size, feature_dim).

        Returns:
            torch.Tensor: The aggregated, non-linearly transformed output tensor.
        """

        gate_logits = self.gate(inputs)

        weights, selected_experts = torch.topk(
            gate_logits, self.args.num_experts_per_tok)

        weights = F.softmax(weights, dim=1, dtype=torch.float).to(inputs.dtype)

        results = torch.zeros_like(inputs)

        for i, expert in enumerate(self.experts):
            batch_idx, nth_expert = torch.where(selected_experts == i)

            results[batch_idx] += weights[batch_idx,
                                          nth_expert, None] * expert(inputs[batch_idx])

        return results
