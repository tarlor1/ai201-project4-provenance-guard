"""
M4 signal verification tests.
Run with: python test_signals.py
"""
from dotenv import load_dotenv
load_dotenv()

from detection.stylometric import detect_stylometric
from detection.llm_signal import detect_llm
from detection.scoring import combine_scores

SAMPLES = {
    "AI text": (
        "Artificial intelligence represents a transformative paradigm shift in modern "
        "society. It is important to note that while the benefits of AI are numerous, "
        "it is equally essential to consider the ethical implications. Furthermore, "
        "stakeholders across various sectors must collaborate to ensure responsible "
        "deployment."
    ),
    "Human text": (
        "ok so i finally tried that new ramen place downtown and honestly? "
        "underwhelming. the broth was fine but they put WAY too much sodium in it and "
        "i was thirsty for like three hours after. my friend got the spicy version and "
        "said it was better. probably wont go back unless someone drags me there"
    ),
    "Formal human": (
        "The relationship between monetary policy and asset price inflation has been "
        "extensively studied in the literature. Central banks face a fundamental "
        "tension between their mandate for price stability and the unintended "
        "consequences of prolonged low interest rates on equity and real estate "
        "valuations."
    ),
    "Light AI edit": (
        "Ive been thinking a lot about remote work lately. There are genuine tradeoffs "
        "-- flexibility and no commute on one side, isolation and blurred work-life "
        "boundaries on the other. Studies show productivity varies widely by "
        "individual and role type."
    ),
}


def test_stylometric_only():
    print("\n=== Stylometric signal (no API calls) ===")
    print(f"{'Label':<20} {'variance':>10} {'ttr':>8} {'punct':>8} {'stylo':>8}")
    print("-" * 60)
    for label, text in SAMPLES.items():
        score, subs = detect_stylometric(text)
        print(
            f"{label:<20} "
            f"{subs['variance_score']:>10.4f} "
            f"{subs['ttr_score']:>8.4f} "
            f"{subs['punct_score']:>8.4f} "
            f"{score:>8.4f}"
        )


def test_combined():
    print("\n=== Both signals + combined score ===")
    print(f"{'Label':<20} {'llm':>8} {'stylo':>8} {'combined':>10} {'attribution':>12}")
    print("-" * 68)
    for label, text in SAMPLES.items():
        llm = detect_llm(text)
        stylo, _ = detect_stylometric(text)
        result = combine_scores(llm, stylo)
        print(
            f"{label:<20} "
            f"{llm:>8.4f} "
            f"{stylo:>8.4f} "
            f"{result['combined_score']:>10.4f} "
            f"{result['attribution']:>12}"
        )


def test_threshold_boundaries():
    print("\n=== Threshold boundary verification ===")
    cases = [
        (0.82, 0.82, "AI",        "combined=0.82 should be AI"),
        (0.60, 0.60, "Uncertain", "combined=0.60 should be Uncertain"),
        (0.51, 0.51, "Uncertain", "combined=0.51 should be Uncertain (not AI)"),
        (0.30, 0.30, "Human",     "combined=0.30 should be Human"),
    ]
    all_pass = True
    for llm, stylo, expected, description in cases:
        # Force combined = input by making both signals equal (0.6x + 0.4x = x)
        result = combine_scores(llm, stylo)
        actual = result["attribution"]
        status = "PASS" if actual == expected else "FAIL"
        if status == "FAIL":
            all_pass = False
        print(f"  {status}  {description}  → got {actual}")
    if all_pass:
        print("  All threshold checks passed.")


def test_short_text():
    print("\n=== Short text (< 3 sentences) ===")
    short = "This is a single sentence with no variation."
    score, subs = detect_stylometric(short)
    print(f"  variance_score: {subs['variance_score']} (expect 0.5 — insufficient data)")
    print(f"  ttr_score:      {subs['ttr_score']:.4f}")
    print(f"  final score:    {score:.4f}")


if __name__ == "__main__":
    test_stylometric_only()
    test_threshold_boundaries()
    test_short_text()
    print("\n(Running combined test — requires Groq API calls...)")
    test_combined()
