"""M5: guardrails — PII redaction, blocked topics, JSON-schema validation.

Redaction happens before requests are sent to providers and before anything
is stored (traces keep only redacted input implicitly because they operate on
the redacted copies).
"""
import json
import logging
import re
from typing import Any, Optional

import jsonschema

logger = logging.getLogger("tomato.guardrails")

# --- PII patterns (India-focused) ---
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\+)\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")

REDACTIONS = [
    (AADHAAR_RE, "[REDACTED_AADHAAR]"),
    (PAN_RE, "[REDACTED_PAN]"),
    (EMAIL_RE, "[REDACTED_EMAIL]"),
    (PHONE_RE, "[REDACTED_PHONE]"),
]


class BlockedTopicError(Exception):
    def __init__(self, topic: str):
        self.topic = topic
        super().__init__(f"request touches blocked topic: {topic}")


def redact_text(text: str) -> str:
    """Replace email / phone / Aadhaar / PAN with placeholders."""
    if not text:
        return text
    for pattern, replacement in REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def redact_messages(messages: list[dict]) -> list[dict]:
    """Redact PII in every message content before it leaves the gateway."""
    out = []
    for msg in messages:
        msg = dict(msg)
        if msg.get("content"):
            msg["content"] = redact_text(msg["content"])
        out.append(msg)
    return out


def check_blocked_topics(messages: list[dict], blocked_topics: list[str]) -> None:
    """Raise BlockedTopicError when a blocked topic appears in the conversation."""
    if not blocked_topics:
        return
    text = " ".join((m.get("content") or "") for m in messages).lower()
    for topic in blocked_topics:
        if topic and topic.lower() in text:
            raise BlockedTopicError(topic)


# --- JSON validation with one repair retry ---

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(content: Optional[str]) -> tuple[Optional[Any], Optional[str]]:
    """Extract and parse JSON from a completion. Returns (obj, error)."""
    if not content:
        return None, "empty response"
    candidate = content.strip()
    fence = _JSON_FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError:
        pass
    # last resort: first {...} or [...] block
    start = min(
        (i for i in (candidate.find("{"), candidate.find("[")) if i != -1),
        default=-1,
    )
    if start == -1:
        return None, "no JSON found in response"
    end = max(candidate.rfind("}"), candidate.rfind("]"))
    try:
        return json.loads(candidate[start : end + 1]), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"


def validate_json(content: Optional[str], schema: dict) -> tuple[Optional[Any], Optional[str]]:
    """Validate extracted JSON against a JSON schema. Returns (obj, error)."""
    obj, err = extract_json(content)
    if err:
        return None, err
    try:
        jsonschema.validate(obj, schema)
        return obj, None
    except jsonschema.ValidationError as exc:
        return obj, exc.message


def repair_messages(messages: list[dict], error: str, schema: dict) -> list[dict]:
    """Build the retry conversation for the one automatic repair attempt."""
    return messages + [
        {
            "role": "assistant",
            "content": "__LAST_MODEL_OUTPUT__",  # replaced by caller with the raw output
        },
        {
            "role": "user",
            "content": (
                "Your previous answer was not valid JSON matching the required "
                f"schema. Validation error: {error}. Respond again with ONLY a "
                "JSON object matching this schema exactly, no prose, no code "
                f"fences:\n{json.dumps(schema)}"
            ),
        },
    ]
