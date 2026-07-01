import os
import json
from groq import Groq

_client: Groq | None = None

_PROMPT = """\
You are a forensic text analyst who distinguishes AI-generated from human-written text.

AI-generated text specifically tends to show:
- Formulaic transitions used as filler: "Furthermore", "It is important to note that",
  "It is equally essential to", "It is worth mentioning"
- Perfectly balanced paragraph structure where every sentence carries equal weight
- Hedging at scale: vague collective nouns like "stakeholders", "various sectors",
  "numerous benefits" with no specific referents
- No personal voice, no asymmetry, no moment where one idea gets more space than another
- Uniform sentence length throughout the entire passage

Human-written text — including formal academic or professional writing — tends to show:
- Variation in sentence rhythm even when the register is formal
- Specific claims tied to particular evidence, not vague generalities
- Some authorial presence: emphasis, qualification, or an unexpected turn of phrase
- Natural unevenness: some sentences are longer because the idea needed more room
- Domain-specific precision rather than generic corporate/academic vocabulary

IMPORTANT: Formal tone, academic register, and technical vocabulary alone are NOT
indicators of AI generation. Score them low unless they also show the AI-specific
markers above.

Also watch for the "lightly edited AI" pattern:
- A conversational or personal opening ("I've been thinking...", "Lately I've noticed...")
  that sounds human, followed by a body that presents perfectly balanced tradeoffs,
  uses generic citations ("Studies show...", "Research indicates..."), and lacks any
  specific personal detail or evidence
- Score based on the STRUCTURE AND CONTENT OF THE BODY, not the opening hook
- If the opening is personal but the rest reads like a structured AI summary, score it high

Rate this content on a 0–100 integer scale:
  0   = definitely human-authored
  100 = definitely AI-generated

Use the full range. Do not round to multiples of 10.
Return ONLY valid JSON: {{"ai_probability_pct": <integer 0-100>}}

Content to analyze:
{text}"""


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable not set")
        _client = Groq(api_key=api_key)
    return _client


def detect_llm(text: str) -> float:
    """Estimate AI-generation probability via Groq LLM. Returns float in [0.0, 1.0]."""
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    client = _get_client()
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": _PROMPT.format(text=text[:4000])}],
        temperature=0,
        max_tokens=50,
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if the model wrapped the JSON
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw

    data = json.loads(raw)
    score = int(data["ai_probability_pct"]) / 100.0
    return max(0.0, min(1.0, score))
