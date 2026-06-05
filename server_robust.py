"""
@File    : server_robust.py
@Title   : Causality-Driven Robust Aggregation Protocol for FedCURE
@Section : Section 4.2 - Causality-Driven Robust Aggregation Protocol
@Desc    : Core server-side middleware to defend against heterogeneous data
           corruption and Byzantine sensor failures. Implements asymmetric
           trust evaluation via topological causal violation scoring.
"""

import torch
import torch.nn.functional as F
from typing import List, Dict


class CausalityDrivenAggregator:
    def __init__(self, gamma1: float = 1.0, gamma2: float = 1.0, tau: float = 1.0):
        """
        :param gamma1: Sensitivity hyperparameter for causal violation penalty (Eq. 8).
        :param gamma2: Sensitivity hyperparameter for data missingness penalty (Eq. 8).
        :param tau: Temperature scaling for the information gating override (Eq. 9).
        """
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.tau = tau

    def compute_causal_violation_score(self,
                                       S_k: torch.Tensor,
                                       S_global: torch.Tensor) -> torch.Tensor:
        """
        Eq. 7: Computes the Topology-Aware Causal Violation Score (\\nu_k^{(t)}).
        Recognizes that destroying core hub nodes triggers severe systemic cascading failures.

        :param S_k: Local continuous causal skeleton matrix of client k. Shape: (D, D)
        :param S_global: Global consensus causal skeleton. Shape: (D, D)
        :return: Scalar tensor representing the violation score.
        """
        D = S_global.size(0)

        # Construct topological importance weight matrix W_topo based on global in/out degrees
        # (Hub nodes receive exponentially/linearly higher structural penalty weights)
        in_degrees = torch.sum(torch.abs(S_global), dim=0, keepdim=True)
        out_degrees = torch.sum(torch.abs(S_global), dim=1, keepdim=True)
        W_topo = (out_degrees @ in_degrees)  # Outer product, Shape: (D, D)

        # Normalize topological weights to prevent gradient explosion
        W_topo = W_topo / (torch.max(W_topo) + 1e-8)

        # Compute Frobenius norm of the topology-weighted deviation
        diff = (S_k - S_global) * W_topo  # Hadamard product \odot
        nu_k = (1.0 / (D ** 2)) * torch.norm(diff, p='fro') ** 2

        return nu_k

    def compute_upload_weights(self,
                               violation_scores: torch.Tensor,
                               corruption_rates: torch.Tensor) -> torch.Tensor:
        """
        Eq. 8: Computes the dual-factor upload contribution weight (\\alpha_k^{(t)}).
        Shields the global skeleton from unreliable gradients caused by missing data or structural noise.

        :param violation_scores: Vector of \\nu_k for all clients. Shape: (K,)
        :param corruption_rates: Vector of \\rho_k for all clients. Shape: (K,)
        :return: Normalized softmax weights \\alpha_k for aggregation. Shape: (K,)
        """
        # Calculate unnormalized logits: -(gamma1 * \nu_k + gamma2 * \rho_k)
        penalty_logits = -(self.gamma1 * violation_scores + self.gamma2 * corruption_rates)

        # Softmax inherently handles the exponential normalization defined in Eq. 8
        alpha_weights = F.softmax(penalty_logits, dim=0)

        return alpha_weights

    def aggregate_global_skeleton(self,
                                  client_skeletons: List[torch.Tensor],
                                  alpha_weights: torch.Tensor) -> torch.Tensor:
        """
        Eq. 6 (Download): Weighted aggregation to distill the global invariant causal graph.

        :param client_skeletons: List of uploaded S^{(k)} matrices.
        :param alpha_weights: Robust contribution weights. Shape: (K,)
        :return: Updated global skeleton S_global^{(t+1)}. Shape: (D, D)
        """
        # Stack skeletons into a tensor of shape (K, D, D)
        stacked_S = torch.stack(client_skeletons, dim=0)

        # Reshape alpha for broadcasting: (K, 1, 1)
        alpha_expanded = alpha_weights.view(-1, 1, 1)

        # Execute robust weighted aggregation
        S_global_updated = torch.sum(stacked_S * alpha_expanded, dim=0)

        return S_global_updated

    def compute_download_gating(self, nu_k: torch.Tensor, rho_k: float) -> torch.Tensor:
        """
        Eq. 9: Computes the information gating weight \\beta_k^{(t)} for local repair.
        If environment collapsed (high rho_k, high nu_k), beta -> 1 (strong override).

        :param nu_k: Causal violation score for client k.
        :param rho_k: Heterogeneous corruption rate for client k.
        :return: Beta gating value \\in (0, 1).
        """
        beta_k = 1.0 - torch.exp(-self.tau * rho_k * nu_k)
        # Clamping ensures numerical stability within bounds
        return torch.clamp(beta_k, min=1e-5, max=1.0 - 1e-5)