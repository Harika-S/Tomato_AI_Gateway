"""M5: PII redaction, blocked topics, JSON-schema validation + repair."""
import json

import pytest
import respx

from app.guardrails import guardrails as g
from conftest import OPENAI_CHAT_URL, openai_response

JSON_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


# ------------------------------------------------------------------
# PII redaction (unit)
# ------------------------------------------------------------------


def test_redact_email():
    assert g.redact_text("mail me at priya.sharma@example.com now") == \
        "mail me at [REDACTED_EMAIL] now"


def test_redact_phone():
    assert g.redact_text("call me on 9876543210") == "call me on [REDACTED_PHONE]"
    assert g.redact_text("call me on +919876543210") == "call me on [REDACTED_PHONE]"
    assert g.redact_text("call me on 09876543210") == "call me on [REDACTED_PHONE]"


def test_redact_aadhaar():
    assert g.redact_text("my aadhaar is 1234 5678 9012 ok") == \
        "my aadhaar is [REDACTED_AADHAAR] ok"
    assert g.redact_text("my aadhaar is 123456789012 ok") == \
        "my aadhaar is [REDACTED_AADHAAR] ok"


def test_redact_pan():
    assert g.redact_text("PAN: ABCDE1234F end") == "PAN: [REDACTED_PAN] end"


def test_redact_all_kinds_at_once():
    text = ("Email a@b.com, phone 9876543210, "
            "aadhaar 1234 5678 9012, PAN ABCDE1234F")
    redacted = g.redact_text(text)
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_PAN]" in redacted
    for secret in ("a@b.com", "9876543210", "1234 5678 9012", "ABCDE1234F"):
        assert secret not in redacted


def test_redact_messages_all_contents():
    messages = [
        {"role": "system", "content": "be careful with a@b.com"},
        {"role": "user", "content": "my PAN is ABCDE1234F"},
        {"role": "user", "content": None},
    ]
    out = g.redact_messages(messages)
    assert "[REDACTED_EMAIL]" in out[0]["content"]
    assert "[REDACTED_PAN]" in out[1]["content"]
    assert out[2]["content"] is None
    # originals untouched (redaction works on copies)
    assert "a@b.com" in messages[0]["content"]


def test_redact_empty_and_clean_text():
    assert g.redact_text("") == ""
    assert g.redact_text("no pii here") == "no pii here"


# ------------------------------------------------------------------
# blocked topics (unit + API)
# ------------------------------------------------------------------


def test_blocked_topic_raises():
    with pytest.raises(g.BlockedTopicError) as exc_info:
        g.check_blocked_topics(
            [{"role": "user", "content": "should I invest in crypto?"}], ["crypto"]
        )
    assert exc_info.value.topic == "crypto"


def test_allowed_topics_pass():
    g.check_blocked_topics([{"role": "user", "content": "hello"}], ["crypto"])


def test_no_blocked_topics_is_noop():
    g.check_blocked_topics([{"role": "user", "content": "crypto talk"}], [])


@respx.mock
async def test_blocked_topic_rejected_before_provider(client, onboard):
    route = respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("never"))
    team = await onboard(blocked_topics=["crypto"])
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user", "content": "should I invest in crypto?"}]},
    )
    assert resp.status_code == 400
    assert "blocked topic" in resp.json()["error"]["message"]
    assert route.call_count == 0  # refused before any provider work


@respx.mock
async def test_pii_redacted_before_reaching_provider(client, onboard):
    """PII must be redacted before the request leaves the gateway."""
    route = respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user",
                            "content": "email priya.sharma@example.com phone 9876543210 "
                                       "aadhaar 1234 5678 9012 pan ABCDE1234F"}]},
    )
    assert resp.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    content = sent["messages"][0]["content"]
    for secret in ("priya.sharma@example.com", "9876543210", "1234 5678 9012", "ABCDE1234F"):
        assert secret not in content
    for marker in ("[REDACTED_EMAIL]", "[REDACTED_PHONE]",
                   "[REDACTED_AADHAAR]", "[REDACTED_PAN]"):
        assert marker in content


# ------------------------------------------------------------------
# JSON validation + one repair retry
# ------------------------------------------------------------------


def test_extract_json_plain():
    assert g.extract_json('{"a": 1}') == ({"a": 1}, None)


def test_extract_json_fenced():
    obj, err = g.extract_json('```json\n{"a": 1}\n```')
    assert (obj, err) == ({"a": 1}, None)


def test_extract_json_inside_prose():
    obj, err = g.extract_json('Sure! Here it is: {"a": 1} hope that helps')
    assert (obj, err) == ({"a": 1}, None)


def test_extract_json_invalid():
    obj, err = g.extract_json("no json at all here")
    assert obj is None and err is not None


def test_validate_json_ok():
    obj, err = g.validate_json('{"answer": "tomato"}', JSON_SCHEMA)
    assert (obj, err) == ({"answer": "tomato"}, None)


def test_validate_json_schema_violation():
    obj, err = g.validate_json('{"wrong": "field"}', JSON_SCHEMA)
    assert obj == {"wrong": "field"}
    assert err is not None  # missing required "answer"


def test_repair_messages_shape():
    messages = [{"role": "user", "content": "give me json"}]
    repaired = g.repair_messages(messages, "missing 'answer'", JSON_SCHEMA)
    assert len(repaired) == 3
    assert repaired[1]["content"] == "__LAST_MODEL_OUTPUT__"
    assert "missing 'answer'" in repaired[2]["content"]
    assert json.dumps(JSON_SCHEMA) in repaired[2]["content"]


@respx.mock
async def test_json_schema_repair_retry_succeeds(client, onboard):
    """One invalid answer -> exactly one automatic repair retry -> success."""
    route = respx.post(OPENAI_CHAT_URL).mock(side_effect=[
        openai_response("Sure! The answer is definitely a tomato."),   # invalid JSON
        openai_response('{"answer": "tomato"}'),                      # repaired
    ])
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user", "content": "give me json"}],
              "json_schema": JSON_SCHEMA},
    )
    assert resp.status_code == 200
    assert route.call_count == 2  # exactly one repair retry
    # the repair request carried the validation feedback
    second = json.loads(route.calls[1].request.content)
    assert "not valid JSON" in second["messages"][-1]["content"]


@respx.mock
async def test_json_schema_unrepairable_fails_422(client, onboard):
    """Still invalid after the single repair retry -> 422, no third attempt."""
    route = respx.post(OPENAI_CHAT_URL).mock(side_effect=[
        openai_response("no json here at all"),
        openai_response("still not json"),
    ])
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user", "content": "give me json"}],
              "json_schema": JSON_SCHEMA},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["type"] == "json_validation_error"
    assert route.call_count == 2  # never more than one repair retry


@respx.mock
async def test_valid_json_passes_without_retry(client, onboard):
    route = respx.post(OPENAI_CHAT_URL).mock(
        return_value=openai_response('{"answer": "tomato"}')
    )
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {team['api_key']}"},
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user", "content": "give me json"}],
              "json_schema": JSON_SCHEMA},
    )
    assert resp.status_code == 200
    assert route.call_count == 1
