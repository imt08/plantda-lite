"""
Domain adaptation losses for PlantDA-Lite.

MMD (Maximum Mean Discrepancy) loss aligns feature distributions
between source (PlantVillage) and target (PlantDoc) domains.

LMMD (Local MMD) performs class-conditional alignment using soft
pseudo-labels from the model's own predictions on target data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def lmmd_loss(
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    source_labels: torch.Tensor,
    target_logits: torch.Tensor,
    num_classes: int,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
) -> torch.Tensor:
    """
    Compute Local MMD (LMMD) loss — class-conditional distribution alignment.

    Instead of aligning the entire source and target distributions as one blob,
    LMMD aligns per-class subdomains. Source class membership is known (hard labels);
    target class membership is estimated via softmax predictions (soft weights).

    L_LMMD = sum_c  w_c * MMD(source_c, target_c)

    where source_c are features with label c, and target_c uses soft weights
    from the model's softmax output as class membership probabilities.

    This follows the approach in MSUN (Wu et al., 2023) which uses LMMD
    for plant disease domain adaptation.

    Args:
        source_features: Source domain features (B_s, D)
        target_features: Target domain features (B_t, D)
        source_labels: Source domain labels (B_s,) — hard class indices
        target_logits: Target domain logits (B_t, num_classes) — raw model output
        num_classes: Total number of classes
        kernel_mul: Multiplier for bandwidth sequence
        kernel_num: Number of Gaussian kernels

    Returns:
        Scalar LMMD loss
    """
    batch_s = source_features.size(0)
    batch_t = target_features.size(0)

    # Target soft weights: softmax probabilities as class membership
    target_probs = F.softmax(target_logits, dim=1)  # (B_t, C)

    # Source one-hot encoding
    source_onehot = F.one_hot(source_labels, num_classes).float()  # (B_s, C)

    # Compute per-class weighted MMD
    total_loss = torch.tensor(0.0, device=source_features.device)
    active_classes = 0

    for c in range(num_classes):
        # Source weights for class c (hard: 0 or 1)
        s_weight = source_onehot[:, c]  # (B_s,)
        s_count = s_weight.sum()

        # Target weights for class c (soft: probability of being class c)
        t_weight = target_probs[:, c]  # (B_t,)
        t_count = t_weight.sum()

        # Skip classes with no source samples or negligible target weight
        if s_count < 1 or t_count < 0.5:
            continue

        # Weighted mean features for this class
        # Source: hard selection (only samples of class c)
        s_mask = s_weight > 0
        s_feats_c = source_features[s_mask]  # (n_c, D)

        # Target: soft-weighted mean
        # Weight each target feature by its probability of being class c
        t_weight_norm = t_weight / (t_weight.sum() + 1e-8)  # normalize
        t_feats_weighted = target_features * t_weight_norm.unsqueeze(1)  # (B_t, D)

        # Compute MMD between source class c features and soft-weighted target
        # Use the weighted kernel approach for efficiency
        class_mmd = _weighted_mmd(s_feats_c, target_features, t_weight_norm, kernel_mul, kernel_num)
        total_loss = total_loss + class_mmd
        active_classes += 1

    # Average over active classes
    if active_classes > 0:
        total_loss = total_loss / active_classes

    return total_loss


def _weighted_mmd(
    source: torch.Tensor,
    target: torch.Tensor,
    target_weights: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
) -> torch.Tensor:
    """
    Compute MMD between uniformly-weighted source and soft-weighted target.

    MMD^2 = E_s[k(s,s')] - 2 * E_{s,t}[w_t * k(s,t)] + E_t[w_t * w_t' * k(t,t')]

    Args:
        source: Source features for one class (n_s, D)
        target: All target features (n_t, D)
        target_weights: Normalized soft weights for target (n_t,) — sums to 1
        kernel_mul: Bandwidth multiplier
        kernel_num: Number of kernels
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

    # Extract sub-matrices
    ss = kernel_val[:n_s, :n_s]       # source-source
    st = kernel_val[:n_s, n_s:]       # source-target
    tt = kernel_val[n_s:, n_s:]       # target-target

    # Weighted MMD
    # E[k(s,s')]: uniform over source
    loss_ss = ss.mean()

    # E[w_t * k(s,t)]: weighted by target probs
    loss_st = (st * target_weights.unsqueeze(0)).sum(dim=1).mean()

    # E[w_t * w_t' * k(t,t')]: outer product of weights
    ww = target_weights.unsqueeze(0) * target_weights.unsqueeze(1)  # (n_t, n_t)
    loss_tt = (tt * ww).sum()

    loss = loss_ss - 2 * loss_st + loss_tt
    return loss.clamp(min=0)


class LMMDLoss(nn.Module):
    """
    Local MMD (LMMD) loss module for class-conditional domain adaptation.

    Unlike global MMD which aligns entire distributions, LMMD aligns
    per-class subdomains using soft pseudo-labels from target predictions.

    Usage in training loop:
        lmmd = LMMDLoss(weight=0.1, num_classes=38)
        source_feats = model.forward_features(pv_images)
        target_feats = model.forward_features(pd_images)
        target_logits = model(pd_images)
        loss = ce_loss + lmmd(source_feats, target_feats, source_labels, target_logits)
    """

    def __init__(
        self,
        weight: float = 0.1,
        num_classes: int = 38,
        kernel_mul: float = 2.0,
        kernel_num: int = 5,
    ):
        super().__init__()
        self.weight = weight
        self.num_classes = num_classes
        self.kernel_mul = kernel_mul
        self.kernel_num = kernel_num

    def forward(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        source_labels: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> torch.Tensor:
        return self.weight * lmmd_loss(
            source_features, target_features,
            source_labels, target_logits,
            self.num_classes, self.kernel_mul, self.kernel_num,
        )


class KDLoss(nn.Module):
    """
    Knowledge Distillation loss.

    Combines hard label cross-entropy with soft label KL divergence
    from teacher predictions.

    L = alpha * KL(softmax(student/T), softmax(teacher/T)) * T^2
        + (1 - alpha) * CE(student, hard_labels)
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        """
        Args:
            temperature: Softmax temperature for soft targets (higher = softer)
            alpha: Weight for distillation loss vs hard label loss.
                   1.0 = pure distillation, 0.0 = pure CE.
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        hard_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            student_logits: Student model output (B, C)
            teacher_logits: Teacher model output (B, C) — detached, no grad
            hard_labels: Ground truth class indices (B,)
        """
        T = self.temperature

        # Soft label loss: KL divergence on softened distributions
        soft_student = F.log_softmax(student_logits / T, dim=1)
        soft_teacher = F.softmax(teacher_logits / T, dim=1)
        kd_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (T * T)

        # Hard label loss
        ce_loss = self.ce_loss(student_logits, hard_labels)

        return self.alpha * kd_loss + (1 - self.alpha) * ce_loss
