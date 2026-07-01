import json
import hashlib
from datetime import datetime, timezone
from threading import Lock

_log: list[dict] = []
_store: dict[str, dict] = {}
_lock = Lock()
LOG_FILE = "audit.jsonl"


def _append_to_file(entry: dict) -> None:
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def log_submission(
    content_id: str,
    creator_id: str,
    text: str,
    llm_score: float,
    stylometric_score: float,
    combined_score: float,
    attribution: str,
    confidence_pct: int,
    label_variant: str,
    label_text: str,
) -> dict:
    entry = {
        "event": "submission",
        "content_id": content_id,
        "creator_id": creator_id,
        "text_hash": hashlib.sha256(text.encode()).hexdigest(),
        "text_preview": text[:120],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "llm_score": round(llm_score, 4),
        "stylometric_score": round(stylometric_score, 4),
        "combined_score": round(combined_score, 4),
        "attribution": attribution,
        "confidence": round(combined_score, 4),
        "confidence_pct": confidence_pct,
        "label_variant": label_variant,
        "label_text": label_text,
        "status": "classified",
        "appeals": [],
    }
    with _lock:
        _log.append(entry)
        _store[content_id] = entry
        _append_to_file(entry)
    return entry


def log_appeal(content_id: str, reason: str, previous_status: str) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    appeal_record = {"timestamp": now, "reason": reason}
    appeal_event = {
        "event": "appeal",
        "content_id": content_id,
        "timestamp": now,
        "appeal_reason": reason,
        "previous_status": previous_status,
        "new_status": "under_review",
    }
    with _lock:
        if content_id in _store:
            _store[content_id]["status"] = "under_review"
            _store[content_id]["appeals"].append(appeal_record)
        _log.append(appeal_event)
        _append_to_file(appeal_event)
    return appeal_event


def get_log() -> list[dict]:
    with _lock:
        return list(_log)


def get_entry(content_id: str) -> dict | None:
    with _lock:
        return _store.get(content_id)
