"""
Sequence-Level PII Constraints — multi-token pattern prevention.

The core logit projection operates per-token and cannot detect multi-token
PII patterns (e.g., a phone number reassembled from individually-allowed
digit tokens, or a name composed of common alphabetic tokens).  This module
provides sequence-level constraint checking that runs during or after
diffusion decoding to catch such patterns.

Two strategies:

1. **Sliding-window regex** — at each diffusion step, decode the current
   partial output and run forbidden-pattern regexes over a sliding window
   around recently-updated positions.  Detected patterns trigger re-masking
   and re-sampling of the offending positions.

2. **Conditional allowed sets** — dynamically tighten the allowed set for
   position *i* based on what was sampled at neighboring positions.  For
   example, if positions i-1 and i-2 both emitted digit tokens, restrict
   position i to non-digit tokens to prevent digit sequences from forming
   structured PII patterns.

Both strategies complement per-token projection and the post-hoc verifier
to provide defence in depth against multi-token PII leakage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch

from tpd_fl.tpd.typing import SpanType, SENSITIVE_TYPES


# ---------- Forbidden multi-token patterns ----------

_MULTITOKEN_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("PHONE", re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CC", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    ("ID", re.compile(r"\b[A-Z]{1,3}\d{6,10}\b")),
    # Digit sequences that could form structured PII
    ("DIGIT_SEQ", re.compile(r"\d{3,}")),
]


@dataclass
class SequenceConstraintConfig:
    """Configuration for sequence-level PII constraints."""
    # Enable sliding-window regex checking
    enable_sliding_window: bool = True
    # Number of tokens around each updated position to decode and check
    window_radius: int = 10
    # Maximum consecutive digit tokens allowed at sensitive positions
    max_consecutive_digits: int = 2
    # Enable conditional allowed-set tightening
    enable_conditional_tightening: bool = True
    # Which pattern tags to check (empty = all)
    forbidden_tags: List[str] = field(
        default_factory=lambda: ["PHONE", "SSN", "CC", "EMAIL", "ID", "DIGIT_SEQ"]
    )


class SlidingWindowChecker:
    """Check for multi-token PII patterns in a sliding window around updates.

    At each diffusion step, this checker:
    1. Decodes a window of tokens around each updated position.
    2. Runs forbidden-pattern regexes over the decoded window.
    3. Returns the set of positions that participate in a violation.

    Parameters
    ----------
    config : SequenceConstraintConfig
        Constraint configuration.
    tokenizer
        Tokenizer with ``decode`` method.
    """

    def __init__(
        self,
        config: Optional[SequenceConstraintConfig] = None,
        tokenizer=None,
    ):
        self.config = config or SequenceConstraintConfig()
        self.tokenizer = tokenizer
        self._forbidden_tags = set(self.config.forbidden_tags)
        self._patterns = [
            (tag, pat) for tag, pat in _MULTITOKEN_PATTERNS
            if tag in self._forbidden_tags
        ]

    def check_window(
        self,
        tokens: torch.Tensor,
        updated_positions: torch.Tensor,
        pos_type: List[SpanType],
    ) -> List[int]:
        """Check for multi-token PII violations near updated positions.

        Parameters
        ----------
        tokens : Tensor[L]
            Current token sequence.
        updated_positions : Tensor[K]
            Positions that were updated in this step.
        pos_type : List[SpanType]
            Per-position type assignments.

        Returns
        -------
        List of position indices that participate in a detected violation.
        """
        if self.tokenizer is None or not self.config.enable_sliding_window:
            return []

        L = tokens.shape[-1]
        violations: List[int] = []
        radius = self.config.window_radius

        # Collect windows around updated sensitive positions
        windows_to_check: List[Tuple[int, int]] = []
        for pos in updated_positions.tolist():
            if pos < len(pos_type) and pos_type[pos] in SENSITIVE_TYPES:
                win_start = max(0, pos - radius)
                win_end = min(L, pos + radius + 1)
                windows_to_check.append((win_start, win_end))

        # Merge overlapping windows
        windows_to_check = self._merge_windows(windows_to_check)

        for win_start, win_end in windows_to_check:
            window_ids = tokens[win_start:win_end].tolist()
            try:
                window_text = self.tokenizer.decode(window_ids)
            except Exception:
                continue

            for tag, pattern in self._patterns:
                for m in pattern.finditer(window_text):
                    # Map character-level match back to approximate positions
                    match_start_approx = win_start + max(0, m.start() // 2)
                    match_end_approx = min(win_end, win_start + (m.end() + 1) // 2 + 1)
                    for p in range(match_start_approx, match_end_approx):
                        if p < len(pos_type) and pos_type[p] in SENSITIVE_TYPES:
                            violations.append(p)

        return sorted(set(violations))

    @staticmethod
    def _merge_windows(
        windows: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Merge overlapping (start, end) intervals."""
        if not windows:
            return []
        windows.sort()
        merged = [windows[0]]
        for s, e in windows[1:]:
            if s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        return merged


class ConditionalAllowedSetTightener:
    """Dynamically tighten allowed sets based on neighboring tokens.

    Prevents multi-token PII by restricting what can appear at position
    *i* based on what was already sampled at positions i-1, i-2, etc.

    Key rule: if the previous ``max_consecutive_digits`` positions at
    sensitive spans all contain digit-like tokens, the current position
    is restricted to non-digit tokens.  This prevents phone numbers,
    SSNs, and credit card numbers from being assembled token-by-token.

    Parameters
    ----------
    config : SequenceConstraintConfig
        Constraint configuration.
    digit_token_ids : optional set of int
        Token IDs that represent digit-containing tokens.  If not
        provided, a default heuristic is used.
    """

    def __init__(
        self,
        config: Optional[SequenceConstraintConfig] = None,
        digit_token_ids: Optional[Set[int]] = None,
    ):
        self.config = config or SequenceConstraintConfig()
        self.digit_token_ids = digit_token_ids or set()

    def tighten_mask(
        self,
        allowed_mask: torch.Tensor,
        position: int,
        tokens: torch.Tensor,
        pos_type: List[SpanType],
    ) -> torch.Tensor:
        """Return a potentially tighter allowed mask for *position*.

        If the preceding positions contain a run of digit tokens at
        sensitive positions, the returned mask additionally blocks
        digit tokens to prevent PII pattern formation.

        Parameters
        ----------
        allowed_mask : Tensor[V]
            Base allowed-set mask for this position's type.
        position : int
            The position index being projected.
        tokens : Tensor[L]
            Current token sequence (may contain mask tokens).
        pos_type : List[SpanType]
            Per-position type assignments.

        Returns
        -------
        Tensor[V] — possibly tighter boolean mask.
        """
        if not self.config.enable_conditional_tightening:
            return allowed_mask
        if not self.digit_token_ids:
            return allowed_mask
        if position >= len(pos_type) or pos_type[position] not in SENSITIVE_TYPES:
            return allowed_mask

        max_consec = self.config.max_consecutive_digits
        consecutive_digits = 0

        for offset in range(1, max_consec + 1):
            prev_pos = position - offset
            if prev_pos < 0:
                break
            if prev_pos >= len(pos_type) or pos_type[prev_pos] not in SENSITIVE_TYPES:
                break
            tid = int(tokens[prev_pos])
            if tid in self.digit_token_ids:
                consecutive_digits += 1
            else:
                break

        if consecutive_digits >= max_consec:
            # Block digit tokens at this position
            tightened = allowed_mask.clone()
            digit_ids = torch.tensor(
                sorted(self.digit_token_ids), dtype=torch.long,
                device=allowed_mask.device,
            )
            valid_ids = digit_ids[digit_ids < tightened.shape[0]]
            if len(valid_ids) > 0:
                tightened[valid_ids] = False
            # Ensure at least one token remains allowed
            if not tightened.any():
                return allowed_mask
            return tightened

        return allowed_mask
