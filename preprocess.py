"""
@File    : preprocess.py
@Title   : Heterogeneous Corruption Injector for FedCURE
@Section : Section 3.2 - Heterogeneous Data Corruption Mechanism
@Desc    : This module simulates wide-area IoT sensor failures by generating
           heterogeneous missing masks (M^(k)) and the corrupted observation
           matrix (\\tilde{X}^{(k)} = X^{(k)} \\odot M^{(k)}).
"""

import numpy as np
import torch
from typing import Tuple, Dict


class HeterogeneousCorruptionInjector:
    def __init__(self, seed: int = 42):
        """
        Initialize the corruption injector with a random seed for reproducibility.
        """
        self.seed = seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def generate_mcar_mask(self, shape: Tuple[int, int], rho: float) -> torch.Tensor:
        """
        Generate a Missing Completely at Random (MCAR) mask matrix M^(k).
        :param shape: Shape of the time-series matrix (T, D)
        :param rho: Local corruption rate (\\rho_k)
        :return: Binary mask matrix M^(k) \\in {0, 1}^{T \\times D}
        """
        # 1 means observed, 0 means corrupted/missing
        mask = np.random.rand(*shape) >= rho
        return torch.tensor(mask, dtype=torch.float32)

    def apply_heterogeneous_corruption(self,
                                       raw_data: torch.Tensor,
                                       rho_k: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply heterogeneous corruption to the raw client data X^(k).
        Math: \\tilde{X}^{(k)} = X^{(k)} \\odot M^{(k)}

        :param raw_data: True underlying data X^(k)
        :param rho_k: Client-specific heterogeneous corruption rate
        :return: Tuple of (\\tilde{X}^{(k)}, M^{(k)})
        """
        T, D = raw_data.shape

        # 1. Generate Binary Mask M^(k)
        M_k = self.generate_mcar_mask(shape=(T, D), rho=rho_k)

        # 2. Hadamard Product: Element-wise masking
        X_tilde_k = raw_data * M_k

        return X_tilde_k, M_k


