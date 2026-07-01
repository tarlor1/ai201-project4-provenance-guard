def combine_scores(llm_score: float, stylometric_score: float) -> dict:
    """
    Combine two signal scores into a final attribution.
    Weights: LLM 70%, Stylometric 30%.
    LLM carries higher weight because stylometric heuristics are less reliable for
    short texts (< 200 words), which are the most common submission length.
    Asymmetric thresholds per planning.md:
      >= 0.80 -> AI   (80% confidence required to accuse)
      <= 0.35 -> Human (65% confidence sufficient to confirm)
      else    -> Uncertain
    """
    combined = round(0.7 * llm_score + 0.3 * stylometric_score, 4)

    if combined >= 0.80:
        attribution = "AI"
        confidence_pct = round(combined * 100)
    elif combined <= 0.35:
        attribution = "Human"
        confidence_pct = round((1.0 - combined) * 100)
    else:
        attribution = "Uncertain"
        confidence_pct = round(combined * 100)

    return {
        "combined_score": combined,
        "attribution": attribution,
        "confidence_pct": confidence_pct,
    }
