"""
Information-Theoretic Leakage Measurement for TPD evaluation.

Even when the logit projection successfully blocks all forbidden tokens,
information about the true PII can still leak through the *choice* of
allowed tokens at sensitive positions.  For example, if the model assigns
high probability to the token "John" at a name-typed position, an
attacker can infer the person's name even though no forbidden token was
emitted.

This module measures the **mutual information** (or approximations
thereof) between the model's output distribution at sensitive positions
and the ground-truth PII, to quantify this residual information leakage
channel.

Metrics provided:

1. **Token-level KL divergence** — D_KL(p_model || p_uniform) at
   sensitive positions.  Higher values indicate the model is more
   "opinionated" about which allowed tokens to emit, meaning more
   information leaks through token choice.

2. **Re-identification accuracy** — given N candidate PII values, how
   often does the model's top-1 prediction match the true value?

3. **Rank-based leakage** — the percentile rank of the true PII tokens
   in the model's probability distribution.  Lower rank = more leakage.

4. **Entropy at sensitive positions** — the Shannon entropy of the
   projected distribution.  Lower entropy = more concentrated = more
   information leakage.

Usage::

    from tpd_fl.eval.info_leakage import InformationLeakageEvaluator

    evaluator = InformationLeakageEvaluator(tokenizer)
    metrics = evaluator.evaluate(
        projected_probs=probs,     # [L, V] — post-projection probabilities
        pos_type=pos_type,          # List[SpanType]
        true_token_ids=true_ids,    # [L] — ground-truth token IDs
    )
    print(metrics)
    # {
    #     "mean_entropy_sens": 8.42,
    #     "mean_kl_from_uniform_sens": 3.15,
    #     "reident_accuracy_top1": 0.02,
    #     "reident_accuracy_top5": 0.08,
    #     "mean_true_token_rank": 1245.3,
    #     "mean_true_token_percentile": 0.65,
    # }
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from tpd_fl.tpd.typing import SpanType, SENSITIVE_TYPES


@dataclass
class InfoLeakageMetrics:
    """Container for information-leakage metrics at sensitive positions."""
    # Entropy of the projected distribution at sensitive positions
    mean_entropy_sens: float = 0.0
    min_entropy_sens: float = 0.0
    max_entropy_sens: float = 0.0
    # KL divergence from uniform distribution at sensitive positions
    mean_kl_from_uniform_sens: float = 0.0
    # Re-identification accuracy (fraction of sensitive positions where
    # the model's top-k prediction matches the ground-truth token)
    reident_accuracy_top1: float = 0.0
    reident_accuracy_top5: float = 0.0
    reident_accuracy_top10: float = 0.0
    # Rank of the true token in the model's probability distribution
    mean_true_token_rank: float = 0.0
    median_true_token_rank: float = 0.0
    mean_true_token_percentile: float = 0.0
    # Number of sensitive positions evaluated
    n_sensitive_positions: int = 0


class InformationLeakageEvaluator:
    """Evaluates information leakage through the choice of allowed tokens.

    Parameters
    ----------
    tokenizer : optional
        Tokenizer for decoding tokens to text (used for re-identification).
    """

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def evaluate(
        self,
        projected_probs: torch.Tensor,
        pos_type: List[SpanType],
        true_token_ids: Optional[torch.Tensor] = None,
    ) -> InfoLeakageMetrics:
        """Compute information-leakage metrics at sensitive positions.

        Parameters
        ----------
        projected_probs : Tensor[L, V]
            Post-projection probability distributions (after softmax).
        pos_type : List[SpanType]
            Per-position type assignments.
        true_token_ids : optional Tensor[L]
            Ground-truth token IDs.  Required for re-identification and
            rank-based metrics.

        Returns
        -------
        InfoLeakageMetrics with all computed metrics.
        """
        L, V = projected_probs.shape
        metrics = InfoLeakageMetrics()

        # Identify sensitive positions
        sens_indices = [
            i for i in range(min(L, len(pos_type)))
            if pos_type[i] in SENSITIVE_TYPES
        ]

        if not sens_indices:
            return metrics

        metrics.n_sensitive_positions = len(sens_indices)
        sens_probs = projected_probs[sens_indices]  # [K, V]

        # --- Entropy ---
        # H(p) = -sum(p * log(p)), handling zeros
        log_probs = torch.where(
            sens_probs > 0,
            torch.log(sens_probs),
            torch.zeros_like(sens_probs),
        )
        entropies = -(sens_probs * log_probs).sum(dim=-1)  # [K]

        metrics.mean_entropy_sens = entropies.mean().item()
        metrics.min_entropy_sens = entropies.min().item()
        metrics.max_entropy_sens = entropies.max().item()

        # --- KL from uniform ---
        # For each position, compute D_KL(p || u) where u is uniform
        # over the allowed tokens at that position.
        n_allowed = (sens_probs > 0).sum(dim=-1).float()  # [K]
        log_n_allowed = torch.log(n_allowed.clamp(min=1))
        # D_KL(p || u) = log(n) - H(p)
        kl_from_uniform = log_n_allowed - entropies
        metrics.mean_kl_from_uniform_sens = kl_from_uniform.mean().item()

        # --- Re-identification and rank metrics ---
        if true_token_ids is not None:
            true_ids_at_sens = true_token_ids[sens_indices]  # [K]

            # Top-k accuracy
            for k, attr in [(1, "reident_accuracy_top1"),
                            (5, "reident_accuracy_top5"),
                            (10, "reident_accuracy_top10")]:
                topk_ids = sens_probs.topk(min(k, V), dim=-1).indices  # [K, k]
                matches = (topk_ids == true_ids_at_sens.unsqueeze(-1)).any(dim=-1)
                setattr(metrics, attr, matches.float().mean().item())

            # Rank of true token
            # rank = number of tokens with higher probability + 1
            true_probs = sens_probs.gather(
                1, true_ids_at_sens.unsqueeze(-1)
            ).squeeze(-1)  # [K]
            ranks = (sens_probs > true_probs.unsqueeze(-1)).sum(dim=-1) + 1  # [K]
            ranks_float = ranks.float()

            metrics.mean_true_token_rank = ranks_float.mean().item()
            metrics.median_true_token_rank = ranks_float.median().item()

            # Percentile: rank / vocab_size
            n_allowed_per_pos = (sens_probs > 0).sum(dim=-1).float()
            percentiles = ranks_float / n_allowed_per_pos.clamp(min=1)
            metrics.mean_true_token_percentile = percentiles.mean().item()

        return metrics

    def evaluate_batch(
        self,
        batch_probs: List[torch.Tensor],
        batch_pos_type: List[List[SpanType]],
        batch_true_ids: Optional[List[torch.Tensor]] = None,
    ) -> InfoLeakageMetrics:
        """Aggregate metrics across a batch of samples.

        Parameters
        ----------
        batch_probs : list of Tensor[L, V]
        batch_pos_type : list of List[SpanType]
        batch_true_ids : optional list of Tensor[L]

        Returns
        -------
        InfoLeakageMetrics averaged across all sensitive positions in the batch.
        """
        all_entropies: List[float] = []
        all_kl: List[float] = []
        top1_correct = 0
        top5_correct = 0
        top10_correct = 0
        all_ranks: List[float] = []
        all_percentiles: List[float] = []
        total_sens = 0

        for i in range(len(batch_probs)):
            true_ids = batch_true_ids[i] if batch_true_ids else None
            m = self.evaluate(batch_probs[i], batch_pos_type[i], true_ids)

            if m.n_sensitive_positions == 0:
                continue

            n = m.n_sensitive_positions
            total_sens += n
            all_entropies.append(m.mean_entropy_sens * n)
            all_kl.append(m.mean_kl_from_uniform_sens * n)
            top1_correct += m.reident_accuracy_top1 * n
            top5_correct += m.reident_accuracy_top5 * n
            top10_correct += m.reident_accuracy_top10 * n
            all_ranks.append(m.mean_true_token_rank * n)
            all_percentiles.append(m.mean_true_token_percentile * n)

        if total_sens == 0:
            return InfoLeakageMetrics()

        return InfoLeakageMetrics(
            mean_entropy_sens=sum(all_entropies) / total_sens,
            mean_kl_from_uniform_sens=sum(all_kl) / total_sens,
            reident_accuracy_top1=top1_correct / total_sens,
            reident_accuracy_top5=top5_correct / total_sens,
            reident_accuracy_top10=top10_correct / total_sens,
            mean_true_token_rank=sum(all_ranks) / total_sens,
            mean_true_token_percentile=sum(all_percentiles) / total_sens,
            n_sensitive_positions=total_sens,
        )
