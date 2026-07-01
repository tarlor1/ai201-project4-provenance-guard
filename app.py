import os
import uuid
from flask import Flask, request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv

load_dotenv()

from detection.llm_signal import detect_llm
from detection.stylometric import detect_stylometric
from detection.scoring import combine_scores
from labels import generate_label
import audit

app = Flask(__name__)

limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)


@app.route("/submit", methods=["POST"])
@limiter.limit("10 per minute;100 per day")
def submit():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    text = data.get("text", "").strip()
    creator_id = (data.get("creator_id") or "anonymous").strip() or "anonymous"

    if not text:
        return jsonify({"error": "text field is required and cannot be empty"}), 400

    content_id = str(uuid.uuid4())

    try:
        llm_score = detect_llm(text)
        stylometric_score, _ = detect_stylometric(text)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Detection failed: {str(e)}"}), 500

    result = combine_scores(llm_score, stylometric_score)
    attribution = result["attribution"]
    confidence_pct = result["confidence_pct"]
    combined_score = result["combined_score"]

    label_variant, label_text = generate_label(
        attribution, confidence_pct, combined_score, content_id
    )

    audit.log_submission(
        content_id=content_id,
        creator_id=creator_id,
        text=text,
        llm_score=llm_score,
        stylometric_score=stylometric_score,
        combined_score=combined_score,
        attribution=attribution,
        confidence_pct=confidence_pct,
        label_variant=label_variant,
        label_text=label_text,
    )

    return jsonify({
        "content_id": content_id,
        "attribution": attribution,
        "confidence": combined_score,
        "confidence_pct": confidence_pct,
        "llm_score": round(llm_score, 4),
        "stylometric_score": round(stylometric_score, 4),
        "label_variant": label_variant,
        "label_text": label_text,
        "status": "classified",
    })


@app.route("/appeal", methods=["POST"])
@limiter.limit("5 per hour")
def appeal():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    content_id = (data.get("content_id") or "").strip()
    reason = (data.get("creator_reasoning") or "").strip()

    if not content_id:
        return jsonify({"error": "content_id is required"}), 400
    if len(reason) < 10:
        return jsonify({"error": "creator_reasoning must be at least 10 characters"}), 400

    entry = audit.get_entry(content_id)
    if entry is None:
        return jsonify({"error": "content_id not found"}), 404
    if entry["status"] == "under_review":
        return jsonify({"error": "An appeal for this content is already under review"}), 409

    audit.log_appeal(content_id, reason, entry["status"])

    return jsonify({
        "content_id": content_id,
        "status": "under_review",
        "message": (
            "Your appeal has been received and is under review. "
            "A human reviewer will examine your submission and reasoning."
        ),
    })


@app.route("/status/<content_id>", methods=["GET"])
def get_status(content_id: str):
    entry = audit.get_entry(content_id)
    if entry is None:
        return jsonify({"error": "content_id not found"}), 404
    return jsonify(entry)


@app.route("/log", methods=["GET"])
@limiter.limit("30 per minute")
def get_audit_log():
    return jsonify({"entries": audit.get_log()})


if __name__ == "__main__":
    app.run(debug=True)
