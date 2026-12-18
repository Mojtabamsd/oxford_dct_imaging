"""Strategies for learning from imbalanced data: YOUR WORK STARTS HERE.

Detritus is ~80% of UVP6Net, and some classes have only ~100 images. A model
trained with plain cross-entropy learns to say "detritus" a lot. This module is
where the training script gets its loss function and batch sampler. Only the
plain baselines are implemented; the rest are stubs for you to fill in and
compare:

    python scripts/train_cnn.py --loss focal --sampler none
    python scripts/train_cnn.py --loss ce --sampler balanced-quota

Each stub explains the idea and points to the original paper. These are common
starting points, not the full list: if you have a better or novel idea for
handling the imbalance, add it here (or anywhere else) and compare it.
"""

from __future__ import annotations

import random

import numpy as np
from torch import nn

LOSSES = ("ce", "weighted_ce", "focal", "logit_adjusted")
SAMPLERS = ("none", "weighted-replacement", "balanced-quota")


def class_counts(targets: np.ndarray, num_classes: int) -> np.ndarray:
    """Number of training examples per class index."""
    return np.bincount(np.asarray(targets), minlength=num_classes)


def make_loss(name: str, counts: np.ndarray, tau: float = 1.0):
    """Return a loss ``f(logits, targets) -> scalar`` for training.

    Args:
        name: one of LOSSES.
        counts: training examples per class (from :func:`class_counts`).
        tau: logit adjustment tuning parameter; must be > 0.
    """
    import torch

    if name == "ce":
        return nn.CrossEntropyLoss()

    if name == "weighted_ce":
        weights = 1.0 / np.maximum(counts, 1)
        weights = torch.tensor(weights, dtype=torch.float32)

        def weighted_ce_loss(logits, targets):
            class_weights = weights.to(device=logits.device, dtype=logits.dtype)
            return nn.functional.cross_entropy(logits, targets, weight=class_weights)

        return weighted_ce_loss

    if name == "focal":
        # TODO: focal loss (Lin et al. 2017, https://arxiv.org/abs/1708.02002):
       def focal_loss(logits, targets, gamma=2.0):
            #step 1: compute the cross entropy 
            ce = nn.functional.cross_entropy(logits, targets, reduction='none')

            #step 2: calculate the probability of the true class 
            p_t = torch.exp(-ce)

            #step 3: apply the focal weighting factor 
            loss = (1 - p_t) ** gamma * ce

            #step 4: return the mean loss over the batch
            return loss.mean()
       return focal_loss

    if name == "logit_adjusted":
        # logit-adjusted loss (Menon et al. 2021, https://arxiv.org/abs/2007.07314):
        # add tau * log(prior) to the logits before cross-entropy during training,
        # where prior = counts / counts.sum(). At test time use the raw logits.
        # Bonus: the same adjustment can instead be applied post hoc to a model trained
        # with plain "ce". Compare the two!

        if not np.isinfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and greater than 0")

        log_prior = np.log(counts / counts.sum())   # log(prior), a measure of the class rarity in the training data.
        
        def logit_adjusted_loss(logits, targets):
            """
            Return the logit-adjusted cross-entropy loss for given logits and ground-truth targets.
            """
            prior = torch.as_tensor(
                log_prior, dtype=logits.dtype, device=logits.device # Convert log_prior into a PyTorch tensor to correctly add prior offsets
            )
            return nn.functional.cross_entropy(
                logits + tau * prior,   # Adjusted logits
                targets,                # Ground-truth class labels
            )
        
        return logit_adjusted_loss


    raise ValueError(f"loss must be one of {LOSSES}")

class BalancedQuotaSampler:
    """ Sample training indices using per-class quotas.

    Use the specified quota for each class. If samples_per_class is None,
    split len(targets) draws as evenly as possible across the classes present.
    """

    def __init__(self, targets, samples_per_class):

        # Create a dictionary of each class and its corresponding indices
        indices_by_class = {}
        for index, name in enumerate(targets):
            if name not in indices_by_class:
                indices_by_class[name] = []
            indices_by_class[name].append(index)
        self.indices_by_class = indices_by_class
        if not indices_by_class:
            raise ValueError("balanced-quota requires at least one training image")
        if samples_per_class is None:
            self.base_quota, self.extra_slots = divmod(len(targets), len(indices_by_class))
        else:
            self.base_quota = samples_per_class
            self.extra_slots = 0

    def __iter__(self):
        epoch_indices = []
        classes_with_extra_draws = random.sample(list(self.indices_by_class), self.extra_slots)
        for class_label, indices in self.indices_by_class.items():
            quota = self.base_quota
            if class_label in classes_with_extra_draws:
                quota += 1
            if len(indices) > quota:
                sampled_indices = random.sample(indices, quota)
            elif len(indices) < quota:
                # Keep all original indices and fill the quota by sampling with replacement.
                extra_draws = quota - len(indices)
                extra_indices = random.choices(indices, k=extra_draws)
                sampled_indices = indices + extra_indices
            else:
                sampled_indices = indices
            epoch_indices.extend(sampled_indices)
        random.shuffle(epoch_indices)
        return iter(epoch_indices)

    def __len__(self):
        draws_per_epoch = (len(self.indices_by_class) * self.base_quota) + self.extra_slots
        return draws_per_epoch

def make_sampler(name: str, targets: np.ndarray, *, samples_per_class: int | None = None):
    """Return a torch Sampler for the training DataLoader, or None for plain shuffling.

    Args:
        name: one of SAMPLERS.
        targets: class index of every training example.
        samples_per_class: draws per class for balanced-quota sample. If None, split
         len(targets) draws as evenly as possible among the other classes present.

    """
    if name == "none":
        return None

    if name == "weighted-replacement":
        from torch.utils.data import WeightedRandomSampler

        counts = np.bincount(targets)
        sample_weights = 1.0 / counts[targets]
        return WeightedRandomSampler(sample_weights, num_samples=len(targets), replacement=True)

    if name == "balanced-quota":
        if samples_per_class is not None and samples_per_class < 1:
            raise ValueError(f"samples_per_class must be none or at least 1, got {samples_per_class}")
        else:
            return(BalancedQuotaSampler(targets, samples_per_class=samples_per_class))

    raise ValueError(f"sampler must be one of {SAMPLERS}")
