"""
Domain adaptation losses for PlantDA-Lite.

MMD (Maximum Mean Discrepancy) loss aligns feature distributions
between source (PlantVillage) and target (PlantDoc) domains.
"""

import torch
import torch.nn as nn


def gaussian_kernel(source: torch.Tensor, target: torch.Tensor, kernel_mul: float = 2.0, kernel_num: int = 5) -> torch.Tensor:
    """
    Compute multi-scale Gaussian kernel matrix between source and target features.

    Uses multiple bandwidth values (geometric sequence) and sums them,
    following the standard multi-kernel MMD approach.
    """
    n_s = source.size(0)
    n_t = target.size(0)
    total = torch.cat([source, target], dim=0)  # (n_s + n_t, D)

    # Pairwise squared distances
    total_sq = (total ** 2).sum(dim=1, keepdim=True)
    dist = total_sq + total_sq.t() - 2 * torch.mm(total, total.t())
    dist = dist.clamp(min=0)

    # Bandwidth: median heuristic
    bandwidth = dist.detach().median()
    bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))

    # Sum over multiple bandwidths
    kernel_val = torch.zeros_like(dist)
    for i in range(kernel_num):
        kernel_val += torch.exp(-dist / (bandwidth * (kernel_mul ** i) + 1e-8))

    return kernel_val, n_s, n_t


def mmd_loss(source: torch.Tensor, target: torch.Tensor, kernel_mul: float = 2.0, kernel_num: int = 5) -> torch.Tensor:
    """
    Compute MMD loss between source and target feature vectors.

    MMD(S, T) = E[k(s,s')] - 2*E[k(s,t)] + E[k(t,t')]

    Args:
        source: Source domain features (B_s, D)
        target: Target domain features (B_t, D)
        kernel_mul: Multiplier for bandwidth sequence
        kernel_num: Number of kernels (bandwidths)

    Returns:
        Scalar MMD loss
    """
    kernel_val, n_s, n_t = gaussian_kernel(source, target, kernel_mul, kernel_num)

    ss = kernel_val[:n_s, :n_s]
    st = kernel_val[:n_s, n_s:]
    tt = kernel_val[n_s:, n_s:]

    loss = ss.mean() - 2 * st.mean() + tt.mean()
    return loss.clamp(min=0)


class MMDLoss(nn.Module):
    """
    MMD loss module for unsupervised domain adaptation.

    Usage in training loop:
        mmd = MMDLoss(weight=0.1)
        source_feats = model.forward_features(pv_images)
        target_feats = model.forward_features(pd_images)
        loss = ce_loss + mmd(source_feats, target_feats)
    """

    def __init__(self, weight: float = 0.1, kernel_mul: float = 2.0, kernel_num: int = 5):
        """
        Args:
            weight: Scalar weight applied to MMD loss (lambda in paper)
            kernel_mul: Multiplier for bandwidth sequence
            kernel_num: Number of Gaussian kernels
        """
        super().__init__()
        self.weight = weight
        self.kernel_mul = kernel_mul
        self.kernel_num = kernel_num

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.weight * mmd_loss(source, target, self.kernel_mul, self.kernel_num)
