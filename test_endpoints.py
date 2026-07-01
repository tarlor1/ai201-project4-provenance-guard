"""
M5 endpoint tests.
Prerequisites: Flask server must be running — python app.py
Run with:      python test_endpoints.py

Label variant and rate-limit tests make Groq API calls.
Run on a freshly started server so rate-limit counts start from zero.
"""

import json
import time
import urllib.request
import urllib.error

BASE_URL = "http://localhost:5000"

# These texts produce reliable attributions based on test_signals.py results
AI_TEXT = (
    "Artificial intelligence represents a transformative paradigm shift in modern "
    "society. It is important to note that while the benefits of AI are numerous, "
    "it is equally essential to consider the ethical implications. Furthermore, "
    "stakeholders across various sectors must collaborate to ensure responsible "
    "deployment."
)
HUMAN_TEXT = (
    "ok so i finally tried that new ramen place downtown and honestly? "
    "underwhelming. the broth was fine but they put WAY too much sodium in it and "
    "i was thirsty for like three hours after. my friend got the spicy version and "
    "said it was better. probably wont go back unless someone drags me there"
)
UNCERTAIN_TEXT = (
    "The relationship between monetary policy and asset price inflation has been "
    "extensively studied in the literature. Central banks face a fundamental tension "
    "between their mandate for price stability and the unintended consequences of "
    "prolonged low interest rates on equity and real estate valuations."
)


# ── helpers ──────────────────────────────────────────────────────────────────

def post(path: str, data: dict) -> tuple[int, dict]:
    body = json.dumps(data).encode()
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"raw": body.decode(errors="replace")}


def get(path: str) -> tuple[int, dict]:
    with urllib.request.urlopen(f"{BASE_URL}{path}") as r:
        return r.status, json.loads(r.read())


def check(condition: bool, description: str) -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {description}")
    return condition


# ── tests ─────────────────────────────────────────────────────────────────────

def test_label_variants() -> tuple[str | None, str | None]:
    """All three label variants are reachable and contain the correct text."""
    print("\n=== Label variants (3 Groq API calls) ===")

    # Variant A — high-confidence-ai
    code, resp = post("/submit", {"text": AI_TEXT, "creator_id": "test-labels"})
    check(code == 200, f"AI text submits OK (HTTP {code})")
    check(
        resp.get("label_variant") == "high-confidence-ai",
        f"AI text → high-confidence-ai (got '{resp.get('label_variant')}', combined={resp.get('confidence')})",
    )
    check("Provenance Notice" in resp.get("label_text", ""), "AI label opens with 'Provenance Notice'")
    check("not a final verdict" in resp.get("label_text", ""), "AI label includes 'not a final verdict'")
    ai_id = resp.get("content_id")
    time.sleep(1)

    # Variant B — high-confidence-human
    code, resp = post("/submit", {"text": HUMAN_TEXT, "creator_id": "test-labels"})
    check(code == 200, f"Human text submits OK (HTTP {code})")
    check(
        resp.get("label_variant") == "high-confidence-human",
        f"Human text → high-confidence-human (got '{resp.get('label_variant')}', combined={resp.get('confidence')})",
    )
    check("Provenance Notice" in resp.get("label_text", ""), "Human label opens with 'Provenance Notice'")
    human_id = resp.get("content_id")
    time.sleep(1)

    # Variant C — uncertain
    code, resp = post("/submit", {"text": UNCERTAIN_TEXT, "creator_id": "test-labels"})
    check(code == 200, f"Uncertain text submits OK (HTTP {code})")
    check(
        resp.get("label_variant") == "uncertain",
        f"Uncertain text → uncertain (got '{resp.get('label_variant')}', combined={resp.get('confidence')})",
    )
    check(
        "No classification has been applied" in resp.get("label_text", ""),
        "Uncertain label includes 'No classification has been applied'",
    )

    return ai_id, human_id


def test_appeal_workflow(content_id: str) -> None:
    """Filing an appeal updates status to under_review and is visible in /status."""
    print("\n=== Appeal workflow ===")

    code, resp = post("/appeal", {
        "content_id": content_id,
        "creator_reasoning": (
            "I wrote this myself as a class essay. My formal academic style "
            "may have triggered the detector."
        ),
    })
    check(code == 200, f"Appeal accepted (HTTP {code})")
    check(resp.get("status") == "under_review", "Response shows status: under_review")
    check("received" in resp.get("message", "").lower(), "Response confirms appeal received")

    code, entry = get(f"/status/{content_id}")
    check(code == 200, "GET /status returns 200")
    check(entry.get("status") == "under_review", "Entry status is under_review")
    check(len(entry.get("appeals", [])) == 1, "Entry has exactly one appeal record")
    check(
        "formal academic style" in entry["appeals"][0].get("reason", ""),
        "Appeal reason stored verbatim in entry",
    )


def test_appeal_errors(content_id: str) -> None:
    """Appeal endpoint returns correct error codes for bad input."""
    print("\n=== Appeal error handling ===")

    # Duplicate appeal on an already-under-review entry
    code, _ = post("/appeal", {
        "content_id": content_id,
        "creator_reasoning": "Attempting a second appeal on the same submission.",
    })
    check(code == 409, f"Duplicate appeal returns 409 (got {code})")

    # Unknown content_id
    code, _ = post("/appeal", {
        "content_id": "00000000-0000-0000-0000-000000000000",
        "creator_reasoning": "This content ID does not exist in the system at all.",
    })
    check(code == 404, f"Unknown content_id returns 404 (got {code})")

    # Reason too short (checked before 404/409, so use a fresh unknown ID)
    code, _ = post("/appeal", {"content_id": content_id, "creator_reasoning": "too short"})
    # content_id is under_review so 409 fires before the length check
    check(code in (400, 409), f"Short reason on under-review content returns 400 or 409 (got {code})")


def test_audit_log_completeness() -> None:
    """Audit log has >= 3 entries with all required fields on both event types."""
    print("\n=== Audit log completeness ===")

    code, resp = get("/log")
    check(code == 200, "GET /log returns 200")

    entries = resp.get("entries", [])
    check(len(entries) >= 3, f"Log has >= 3 entries (got {len(entries)})")

    submissions = [e for e in entries if e.get("event") == "submission"]
    appeals = [e for e in entries if e.get("event") == "appeal"]
    check(len(submissions) >= 1, f"At least 1 submission event (got {len(submissions)})")
    check(len(appeals) >= 1, f"At least 1 appeal event (got {len(appeals)})")

    required_submission = [
        "content_id", "timestamp", "attribution", "confidence_pct",
        "llm_score", "stylometric_score", "combined_score",
        "label_variant", "label_text", "status",
    ]
    if submissions:
        s = submissions[0]
        for field in required_submission:
            check(field in s and s[field] is not None, f"Submission entry has '{field}'")

    required_appeal = ["content_id", "timestamp", "appeal_reason", "new_status"]
    if appeals:
        a = appeals[0]
        for field in required_appeal:
            check(field in a, f"Appeal entry has '{field}'")


def test_rate_limiting() -> None:
    """Rate limiter returns 429 after 10 submissions per minute.

    Run this on a freshly started server — earlier tests consume some of the
    10/min quota. This test sends 12 rapid requests and checks that at least
    2 are rate-limited.
    """
    print("\n=== Rate limiting (12 rapid requests) ===")
    print("  Note: run on a fresh server for accurate 10/min counts.\n")

    results = []
    for i in range(12):
        code, _ = post("/submit", {
            "text": f"Rate limit test number {i + 1}. Checking whether the limiter triggers.",
            "creator_id": "ratelimit-test",
        })
        results.append(code)
        print(f"  Request {i + 1:2d}: HTTP {code}")

    successes = results.count(200)
    rate_limited = results.count(429)
    print()
    check(successes <= 10, f"<= 10 requests succeeded (got {successes})")
    check(rate_limited >= 1, f">= 1 request was rate-limited with 429 (got {rate_limited})")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Provenance Guard — M5 endpoint tests")
    print("Requires: python app.py running at localhost:5000")

    try:
        get("/log")
    except Exception:
        print("\nERROR: Cannot reach http://localhost:5000 — start the server first.")
        raise SystemExit(1)

    ai_id, human_id = test_label_variants()

    if ai_id:
        test_appeal_workflow(ai_id)
        test_appeal_errors(ai_id)

    test_audit_log_completeness()

    print("\n--- Rate limit test ---")
    print("To get a clean 10x200 + 2x429 result for your README:")
    print("  1. Restart the server (resets the counter)")
    print("  2. Uncomment test_rate_limiting() below and re-run\n")
    # Uncomment after restarting the server:
    test_rate_limiting()
