"""
Span Typer τ — deterministic pipeline for classifying output positions.

Assigns each token position a SpanType ∈ {PUB, SENS, REG, DERIVED_*}
and a span identifier so that the projection engine can apply the
correct allowed-set mask per position.

The typer supports two detection backends:
  1. **Regex** (default): fast, deterministic, limited to 6 hardcoded
     pattern families (EMAIL, PHONE, SSN, CC, ID, ADDRESS).
  2. **NER** (opt-in): uses a real named-entity recognition model to
     detect names, dates of birth, organisations, and other PII types
     that regex cannot capture.  Requires ``transformers`` at runtime.

When both backends are enabled, their detections are merged and
deduplicated (longest span wins on overlap).
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


class SpanType(Enum):
    """Privacy classification of a token span."""
    PUB = auto()        # Public — unrestricted vocabulary
    SENS = auto()       # Sensitive PII (e.g., name, email, phone)
    REG = auto()        # Regulated data (e.g., SSN, credit card)
    DERIVED_NAME = auto()
    DERIVED_EMAIL = auto()
    DERIVED_PHONE = auto()
    DERIVED_ID = auto()
    DERIVED_CC = auto()
    DERIVED_ADDRESS = auto()


# Mapping from detected entity tag to SpanType
_ENTITY_TO_TYPE: Dict[str, SpanType] = {
    "EMAIL": SpanType.DERIVED_EMAIL,
    "PHONE": SpanType.DERIVED_PHONE,
    "SSN": SpanType.REG,
    "CC": SpanType.DERIVED_CC,
    "ID": SpanType.DERIVED_ID,
    "NAME": SpanType.DERIVED_NAME,
    "ADDRESS": SpanType.DERIVED_ADDRESS,
    # Extended types (detected by extended regex or NER)
    "DOB": SpanType.SENS,
    "IP": SpanType.SENS,
    "URL": SpanType.SENS,
}

# Sensitive types that receive restricted vocabulary
SENSITIVE_TYPES = frozenset({
    SpanType.SENS,
    SpanType.REG,
    SpanType.DERIVED_NAME,
    SpanType.DERIVED_EMAIL,
    SpanType.DERIVED_PHONE,
    SpanType.DERIVED_ID,
    SpanType.DERIVED_CC,
    SpanType.DERIVED_ADDRESS,
})


@dataclass(frozen=True)
class Span:
    """A typed span in the token sequence."""
    start: int          # inclusive token index
    end: int            # exclusive token index
    type: SpanType
    entity_tag: str = ""  # e.g. "EMAIL", "PHONE"
    meta: Dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return self.end - self.start


# ---------- regex detectors ----------

# Patterns operate on the *text* (pre-tokenization).  After detection we
# map character spans → token spans via an offset table.

_PATTERNS: List[Tuple[str, str]] = [
    ("EMAIL", r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    ("PHONE", r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"),
    ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
    ("CC", r"\b(?:\d[ -]*?){13,19}\b"),
    ("ID", r"\b[A-Z]{1,3}\d{6,10}\b"),
    # Simple address heuristic: number + street word
    ("ADDRESS", r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:St|Ave|Blvd|Rd|Dr|Ln|Ct|Way|Pl)\b"),
]

_COMPILED = [(tag, re.compile(pat)) for tag, pat in _PATTERNS]

# Additional regex patterns for PII types that the original set misses.
# These are used when ``extended_regex=True``.
_EXTENDED_PATTERNS: List[Tuple[str, str]] = [
    # Names: two or more capitalised words (simple heuristic)
    ("NAME", r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b"),
    # Date of birth: common date formats
    ("DOB", r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"),
    # IP address (v4)
    ("IP", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    # URL with potential identifying parameters
    ("URL", r"https?://[^\s<>\"']+"),
]

_EXTENDED_COMPILED = [(tag, re.compile(pat)) for tag, pat in _EXTENDED_PATTERNS]

# NER label -> entity tag mapping for HuggingFace token-classification models
_NER_LABEL_MAP: Dict[str, str] = {
    # dslim/bert-base-NER labels
    "PER": "NAME",
    "B-PER": "NAME",
    "I-PER": "NAME",
    "LOC": "ADDRESS",
    "B-LOC": "ADDRESS",
    "I-LOC": "ADDRESS",
    "ORG": "NAME",
    "B-ORG": "NAME",
    "I-ORG": "NAME",
    # SpaCy-style labels
    "PERSON": "NAME",
    "GPE": "ADDRESS",
    "FAC": "ADDRESS",
    "DATE": "DOB",
    "CARDINAL": "ID",
}


# ---------- NER backend abstraction ----------

class NERBackend(ABC):
    """Abstract interface for named-entity recognition backends."""

    @abstractmethod
    def detect(self, text: str) -> List[Tuple[int, int, str]]:
        """Detect entities in *text*.

        Returns list of (char_start, char_end, entity_tag) tuples.
        """
        ...


class HuggingFaceNERBackend(NERBackend):
    """NER backend using a HuggingFace token-classification pipeline.

    Default model: ``dslim/bert-base-NER`` (fast, accurate, widely used).
    Falls back gracefully if ``transformers`` is not installed.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier for a token-classification model.
    device : int
        Device ordinal for the pipeline (-1 = CPU).
    score_threshold : float
        Minimum confidence score to accept an entity.
    label_map : optional dict
        Override mapping from NER labels to TPD entity tags.
    """

    def __init__(
        self,
        model_name: str = "dslim/bert-base-NER",
        device: int = -1,
        score_threshold: float = 0.7,
        label_map: Optional[Dict[str, str]] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.score_threshold = score_threshold
        self.label_map = label_map or dict(_NER_LABEL_MAP)
        self._pipeline = None
        self._available = None

    def _ensure_loaded(self) -> bool:
        """Lazy-load the pipeline on first use."""
        if self._available is not None:
            return self._available
        try:
            from transformers import pipeline as hf_pipeline
            self._pipeline = hf_pipeline(
                "ner",
                model=self.model_name,
                device=self.device,
                aggregation_strategy="simple",
            )
            self._available = True
            logger.info("NER backend loaded: %s", self.model_name)
        except Exception as e:
            logger.warning(
                "NER backend unavailable (%s): %s. "
                "Falling back to regex-only detection. "
                "Install transformers to enable NER: pip install transformers",
                self.model_name, e,
            )
            self._available = False
        return self._available

    def detect(self, text: str) -> List[Tuple[int, int, str]]:
        """Run the NER pipeline and return character-level spans."""
        if not self._ensure_loaded():
            return []

        results: List[Tuple[int, int, str]] = []
        try:
            entities = self._pipeline(text)
            for ent in entities:
                score = ent.get("score", 0.0)
                if score < self.score_threshold:
                    continue
                label = ent.get("entity_group", ent.get("entity", ""))
                tag = self.label_map.get(label)
                if tag is None:
                    continue
                start = ent.get("start", 0)
                end = ent.get("end", 0)
                if start < end:
                    results.append((start, end, tag))
        except Exception as e:
            logger.warning("NER detection failed: %s", e)

        return results


class SpaCyNERBackend(NERBackend):
    """NER backend using a SpaCy model.

    Parameters
    ----------
    model_name : str
        SpaCy model name (e.g. ``en_core_web_lg``).
    label_map : optional dict
        Override mapping from SpaCy entity labels to TPD entity tags.
    """

    def __init__(
        self,
        model_name: str = "en_core_web_lg",
        label_map: Optional[Dict[str, str]] = None,
    ):
        self.model_name = model_name
        self.label_map = label_map or dict(_NER_LABEL_MAP)
        self._nlp = None
        self._available = None

    def _ensure_loaded(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import spacy
            self._nlp = spacy.load(self.model_name)
            self._available = True
            logger.info("SpaCy NER backend loaded: %s", self.model_name)
        except Exception as e:
            logger.warning(
                "SpaCy NER backend unavailable (%s): %s. "
                "Install spacy + model: pip install spacy && "
                "python -m spacy download %s",
                self.model_name, e, self.model_name,
            )
            self._available = False
        return self._available

    def detect(self, text: str) -> List[Tuple[int, int, str]]:
        if not self._ensure_loaded():
            return []

        results: List[Tuple[int, int, str]] = []
        try:
            doc = self._nlp(text)
            for ent in doc.ents:
                tag = self.label_map.get(ent.label_)
                if tag is not None:
                    results.append((ent.start_char, ent.end_char, tag))
        except Exception as e:
            logger.warning("SpaCy NER detection failed: %s", e)

        return results


def _char_to_token_spans(
    char_spans: List[Tuple[int, int, str]],
    offset_mapping: List[Tuple[int, int]],
) -> List[Tuple[int, int, str]]:
    """Convert character-level spans to token-level spans via offset_mapping.

    offset_mapping: list of (char_start, char_end) per token.
    Returns list of (tok_start_inclusive, tok_end_exclusive, entity_tag).
    """
    token_spans = []
    for cs, ce, tag in char_spans:
        tok_start: Optional[int] = None
        tok_end: Optional[int] = None
        for idx, (ts, te) in enumerate(offset_mapping):
            if te <= cs:
                continue
            if ts >= ce:
                break
            if tok_start is None:
                tok_start = idx
            tok_end = idx + 1
        if tok_start is not None and tok_end is not None:
            token_spans.append((tok_start, tok_end, tag))
    return token_spans


class SpanTyper:
    """Span typing pipeline with pluggable NER backends.

    Steps:
    1. Regex detectors for EMAIL / PHONE / SSN / CC / ID / ADDRESS
       (plus optional extended patterns for NAME, DOB, IP, URL).
    2. (Optional) NER backend — detects entities that regex cannot
       capture (e.g. person names, organisations, locations).
    3. Merge + deduplicate overlapping spans (longest wins).
    4. Policy overrides (denylist / allowlist positions).

    The typer operates on *text* and an offset_mapping that maps tokens
    back to characters (as produced by HuggingFace tokenizers with
    ``return_offsets_mapping=True``).

    Parameters
    ----------
    use_ner : bool
        Enable the NER backend for entity detection.
    ner_backend : optional NERBackend
        A concrete NER backend instance.  If ``use_ner=True`` and no
        backend is provided, a :class:`HuggingFaceNERBackend` is created
        with default settings (``dslim/bert-base-NER``).
    extended_regex : bool
        Enable extended regex patterns (NAME, DOB, IP, URL) beyond the
        core 6.  These have higher false-positive rates but catch more
        PII types.
    denylist_positions : optional list of int
        Force these positions to SENS regardless of detection.
    allowlist_positions : optional list of int
        Force these positions to PUB regardless of detection.
    extra_patterns : optional list of (tag, pattern_str)
        Additional regex patterns to include in detection.
    """

    def __init__(
        self,
        use_ner: bool = False,
        ner_backend: Optional[NERBackend] = None,
        extended_regex: bool = False,
        denylist_positions: Optional[List[int]] = None,
        allowlist_positions: Optional[List[int]] = None,
        extra_patterns: Optional[List[Tuple[str, str]]] = None,
    ):
        self.use_ner = use_ner
        self.extended_regex = extended_regex
        self.denylist_positions = set(denylist_positions or [])
        self.allowlist_positions = set(allowlist_positions or [])

        # Build regex pattern list
        self._patterns = list(_COMPILED)
        if extended_regex:
            self._patterns.extend(_EXTENDED_COMPILED)
        if extra_patterns:
            for tag, pat in extra_patterns:
                self._patterns.append((tag, re.compile(pat)))

        # NER backend
        if use_ner and ner_backend is not None:
            self._ner_backend: Optional[NERBackend] = ner_backend
        elif use_ner:
            self._ner_backend = HuggingFaceNERBackend()
        else:
            self._ner_backend = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def type_text(
        self,
        text: str,
        offset_mapping: List[Tuple[int, int]],
        seq_len: Optional[int] = None,
    ) -> Tuple[List[Span], List[SpanType], List[int]]:
        """Run the full typing pipeline.

        Returns
        -------
        spans : List[Span]
            Detected typed spans (sorted by start position).
        pos_type : List[SpanType]
            Per-token type assignment (length ``seq_len``).
        pos_span_id : List[int]
            Per-token span identifier (−1 for PUB positions).
        """
        L = seq_len or len(offset_mapping)

        # Step 1 — regex detection (character level)
        char_spans = self._detect_regex(text)

        # Step 2 — optional NER (placeholder)
        if self.use_ner:
            char_spans.extend(self._detect_ner(text))

        # Deduplicate overlapping character spans (longest wins)
        char_spans = self._deduplicate(char_spans)

        # Map to token level
        tok_spans = _char_to_token_spans(char_spans, offset_mapping)

        # Build Span objects
        spans: List[Span] = []
        for sid, (ts, te, tag) in enumerate(tok_spans):
            stype = _ENTITY_TO_TYPE.get(tag, SpanType.SENS)
            spans.append(Span(start=ts, end=te, type=stype, entity_tag=tag))

        # Initialise per-position arrays
        pos_type: List[SpanType] = [SpanType.PUB] * L
        pos_span_id: List[int] = [-1] * L

        for sid, span in enumerate(spans):
            for i in range(span.start, min(span.end, L)):
                pos_type[i] = span.type
                pos_span_id[i] = sid

        # Step 3 — policy overrides
        for i in self.denylist_positions:
            if 0 <= i < L:
                if pos_type[i] == SpanType.PUB:
                    pos_type[i] = SpanType.SENS
        for i in self.allowlist_positions:
            if 0 <= i < L:
                pos_type[i] = SpanType.PUB
                pos_span_id[i] = -1

        return spans, pos_type, pos_span_id

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_regex(self, text: str) -> List[Tuple[int, int, str]]:
        results: List[Tuple[int, int, str]] = []
        for tag, pattern in self._patterns:
            for m in pattern.finditer(text):
                results.append((m.start(), m.end(), tag))
        return results

    def _detect_ner(self, text: str) -> List[Tuple[int, int, str]]:
        """Run the NER backend to detect entities in *text*.

        Returns character-level spans as (start, end, entity_tag) tuples.
        Falls back to empty list if no backend is configured or if the
        backend is unavailable at runtime.
        """
        if self._ner_backend is None:
            return []
        return self._ner_backend.detect(text)

    @staticmethod
    def _deduplicate(
        spans: List[Tuple[int, int, str]],
    ) -> List[Tuple[int, int, str]]:
        """Remove overlapping spans — longest span wins on conflict."""
        if not spans:
            return spans
        # Sort by start, then by descending length
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        deduped: List[Tuple[int, int, str]] = []
        last_end = -1
        for s, e, tag in spans:
            if s >= last_end:
                deduped.append((s, e, tag))
                last_end = e
        return deduped
