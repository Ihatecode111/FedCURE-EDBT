"""
@File    : materialized_views.py
@Title   : Zero-Downtime Continual Evolution via Causal Materialized Views (CMV)
@Section : Section 4.3 - Zero-Downtime Continual Evolution via Causal Views
@Desc    : Database-inspired materialized views manager. Physically decouples
           exorbitant graph evolution computations from online imputation services
           to facilitate O(1) onboarding of dynamic nodes.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Tuple


class CausalMaterializedViewEngine:
    def __init__(self, num_views: int, signature_dim: int):
        """
        :param num_views: Constant M, the number of multi-scale pre-computed views.
        :param signature_dim: Dimension of the semantic anchor vector (d_sig).
        """
        self.num_views = num_views
        self.signature_dim = signature_dim

        # Cache to store statically materialized views in the server memory
        # Keys are view indices (m), values are tuples of (S_c^{(m)}, q_m)
        self.view_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def asymmetric_causal_coarsening(self,
                                     S_global: torch.Tensor,
                                     U_m: torch.Tensor,
                                     V_m: torch.Tensor) -> torch.Tensor:
        """
        Eq. 11: Asymmetric Causal-Flow Preserving Coarsening.
        Ensures directionality of causal information flow (source to target) is preserved.

        :param S_global: Global causal skeleton. Shape: (D, D)
        :param U_m: Causal-source projector matrix. Shape: (D, D_coarse)
        :param V_m: Causal-target projector matrix. Shape: (D, D_coarse)
        :return: Coarsened multi-scale view S_c^{(m)}. Shape: (D_coarse, D_coarse)
        """
        # Strict Orthogonality Check (U_m^T * V_m = 0 constraint to avert spurious cycles)
        ortho_check = torch.matmul(U_m.T, V_m)
        # In a strict production environment, we enforce this structurally during optimization.
        # Here we perform an assertion to guarantee theoretical correctness.
        assert torch.allclose(ortho_check, torch.zeros_like(ortho_check), atol=1e-4), \
            "Orthogonality constraint U_m^T V_m = 0 violated. Causal directionality compromised."

        # Generate the coarsened view
        S_c_m = U_m.T @ S_global @ V_m

        return S_c_m

    def materialize_view(self,
                         view_id: int,
                         S_c_m: torch.Tensor,
                         anchor_q_m: torch.Tensor) -> None:
        """
        Stores the pre-computed coarsened view and its semantic anchor vector q_m
        into the server's static cache during low-load temporal windows.

        :param view_id: The index m.
        :param S_c_m: Coarsened causal view.
        :param anchor_q_m: Semantic anchor vector representing the regime context.
        """
        # L2 normalize the anchor vector statically to save online computation overhead
        q_m_normalized = F.normalize(anchor_q_m, p=2, dim=0)
        self.view_cache[view_id] = (S_c_m, q_m_normalized)

    def approximate_view_query(self, e_new: torch.Tensor) -> torch.Tensor:
        """
        Eq. 13: O(1) Approximate View Query for Zero-Downtime Onboarding.
        Instantaneously retrieves the most congruent causal prior via inner-product matching.

        :param e_new: Cold-start signature extracted by frozen local Mamba (Eq. 12).
                      Shape: (d_sig,)
        :return: The perfectly matched causal materialized view S_c^{(m^*)}.
        """
        if not self.view_cache:
            raise RuntimeError("View Cache is empty. Cannot perform approximate query.")

        # L2 normalize the incoming node signature
        e_new_normalized = F.normalize(e_new, p=2, dim=0)

        best_match_score = -float('inf')
        best_view_id = -1

        # O(M) lookup complexity where M is the constant number of views
        for m, (S_c, q_m_normalized) in self.view_cache.items():
            # Inner-product matching (Cosine similarity due to prior L2 normalization)
            similarity_score = torch.dot(e_new_normalized, q_m_normalized).item()

            if similarity_score > best_match_score:
                best_match_score = similarity_score
                best_view_id = m

        # Dispatch the hit view directly to the new node to serve as its topological prior
        dispatched_view = self.view_cache[best_view_id][0]

        return dispatched_view