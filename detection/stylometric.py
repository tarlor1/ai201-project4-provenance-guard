import re
import math
import string


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _sentence_length_variance_score(text: str) -> float:
    """Low variance → AI-like (uniform sentences). Returns score in [0.0, 1.0]."""
    sentences = _split_sentences(text)
    if len(sentences) < 2:
        return 0.5  # too short for reliable estimate
    lengths = [len(s.split()) for s in sentences]
    mean = sum(lengths) / len(lengths)
    std_dev = math.sqrt(sum((l - mean) ** 2 for l in lengths) / len(lengths))
    # Reference: AI std_dev ≈ 0–4, Human ≈ 4–15. Normalize over [0, 15], then invert.
    return 1.0 - min(std_dev / 15.0, 1.0)


def _ttr_score(text: str) -> float:
    """Low type-token ratio → AI-like (less vocabulary diversity). Returns score in [0.0, 1.0].

    TTR is unreliable on short texts (< 3 sentences) because both AI and human text
    at that length have high TTR due to low word reuse. Return neutral 0.5 in that case.
    For longer texts, AI reuse patterns become visible.
    """
    if len(_split_sentences(text)) < 3:
        return 0.5  # insufficient length for TTR to be meaningful
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.5
    ttr = len(set(words)) / len(words)
    # Reference for 100–300 word texts: Human ≈ 0.70–0.90, AI ≈ 0.55–0.75.
    # Normalize over [0.55, 0.90], invert so low TTR = high AI score.
    MIN_TTR, MAX_TTR = 0.55, 0.90
    normalized = (ttr - MIN_TTR) / (MAX_TTR - MIN_TTR)
    return 1.0 - max(0.0, min(1.0, normalized))


def _punctuation_density_score(text: str) -> float:
    """Moderate, predictable punctuation → AI-like. Returns score in [0.0, 1.0]."""
    if not text:
        return 0.5
    density = sum(1 for c in text if c in string.punctuation) / len(text)
    # AI tends to 0.03–0.06 (moderate). Human ranges wider: 0.01–0.10.
    # Bell curve centered on AI sweet spot at 0.045; half-width 0.05.
    dist = abs(density - 0.045)
    return max(0.0, 1.0 - dist / 0.05)


def detect_stylometric(text: str) -> tuple[float, dict]:
    """
    Estimate AI-generation probability from stylometric heuristics.
    Returns (score, sub_scores) where score is in [0.0, 1.0].
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")
    v = _sentence_length_variance_score(text)
    t = _ttr_score(text)
    p = _punctuation_density_score(text)
    # Weighted average: variance most reliable across text lengths; TTR unreliable short.
    score = 0.5 * v + 0.2 * t + 0.3 * p
    return round(score, 4), {"variance_score": round(v, 4), "ttr_score": round(t, 4), "punct_score": round(p, 4)}
