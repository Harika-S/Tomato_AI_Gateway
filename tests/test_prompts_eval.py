"""M6: prompt registry, versioning, promotion without redeploy, and the
background evaluation runner (V1 vs V2 and model-vs-model comparisons)."""
import asyncio
import json

import respx
from sqlalchemy import select

from app.database import SessionLocal
from app.models import EvalJob, EvalResult, Prompt
from app.prompts import registry as prompt_registry
from conftest import (ADMIN_HEADERS, ANTHROPIC_URL, OPENAI_CHAT_URL,
                      anthropic_response, openai_response, poll_until)


def _headers(team):
    return {"Authorization": f"Bearer {team['api_key']}"}


# ------------------------------------------------------------------
# prompt registry (unit)
# ------------------------------------------------------------------


def test_render_substitutes_variables():
    template = "Hello {{name}}, you are a {{role}} assistant."
    assert prompt_registry.render(template, {"name": "Priya", "role": "helpful"}) == \
        "Hello Priya, you are a helpful assistant."


def test_render_unknown_variable_becomes_empty():
    assert prompt_registry.render("value: {{missing}}", {}) == "value: "


def test_render_no_variables_is_unchanged():
    assert prompt_registry.render("plain template", None) == "plain template"


async def test_registry_versioning_and_promotion():
    async with SessionLocal() as db:
        prompt = await prompt_registry.create_prompt(db, "policy", "template v1", "test")
        v1 = await prompt_registry.get_version(db, prompt, 1)
        assert v1.is_active is True

        v2 = await prompt_registry.add_version(db, prompt.id, "template v2")
        assert v2.version == 2
        assert v2.is_active is False

        # active version is still v1 until promotion
        active = await prompt_registry.get_version(db, prompt, None)
        assert active.version == 1

        # promote v2 — takes effect on the next request, no redeploy
        promoted = await prompt_registry.promote_version(db, prompt, 2)
        assert promoted.version == 2
        active = await prompt_registry.get_version(db, prompt, None)
        assert active.version == 2
        assert (await prompt_registry.get_version(db, prompt, 1)).is_active is False
        await db.commit()


async def test_registry_unknown_prompt_raises():
    async with SessionLocal() as db:
        try:
            await prompt_registry.get_prompt(db, "does-not-exist")
            raise AssertionError("expected PromptNotFoundError")
        except prompt_registry.PromptNotFoundError:
            pass


# ------------------------------------------------------------------
# prompt registry (API)
# ------------------------------------------------------------------


async def test_prompt_endpoints_require_admin(client):
    resp = await client.post("/api/prompts",
                             json={"name": "x", "template": "y"})
    assert resp.status_code == 401


async def test_prompt_crud_versions_and_promotion(client):
    resp = await client.post(
        "/api/prompts", headers=ADMIN_HEADERS,
        json={"name": "greeting", "template": "Say hi to {{name}}", "description": "test"},
    )
    assert resp.status_code == 200
    prompt_id = resp.json()["prompt_id"]
    assert resp.json()["versions"] == [1]

    resp = await client.post(
        "/api/prompts/greeting/versions", headers=ADMIN_HEADERS,
        json={"template": "Say hello to {{name}}"},
    )
    assert resp.status_code == 200
    assert resp.json()["version"] == 2

    resp = await client.get("/api/prompts/greeting", headers=ADMIN_HEADERS)
    assert resp.status_code == 200
    versions = resp.json()["versions"]
    assert [v["version"] for v in versions] == [1, 2]

    # promote v2 — no redeploy needed
    resp = await client.post(
        "/api/prompts/greeting/promote", headers=ADMIN_HEADERS,
        json={"version": 2},
    )
    assert resp.status_code == 200
    assert resp.json()["promoted_version"] == 2

    resp = await client.get("/api/prompts/greeting", headers=ADMIN_HEADERS)
    active = [v for v in resp.json()["versions"] if v["is_active"]]
    assert [v["version"] for v in active] == [2]

    # unknown prompt -> 404
    resp = await client.get("/api/prompts/unknown", headers=ADMIN_HEADERS)
    assert resp.status_code == 404


@respx.mock
async def test_chat_uses_versioned_prompt(client, onboard):
    """A prompt reference renders variables into the system message."""
    await client.post(
        "/api/prompts", headers=ADMIN_HEADERS,
        json={"name": "persona", "template": "You are a {{style}} assistant."},
    )
    route = respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard()

    resp = await client.post(
        "/v1/chat/completions",
        headers=_headers(team),
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user", "content": "hi"}],
              "prompt": {"name": "persona", "version": 1,
                         "variables": {"style": "helpful"}}},
    )
    assert resp.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    assert sent["messages"][0] == {
        "role": "system", "content": "You are a helpful assistant."
    }


@respx.mock
async def test_unknown_prompt_reference_returns_404(client, onboard):
    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("ok"))
    team = await onboard()
    resp = await client.post(
        "/v1/chat/completions",
        headers=_headers(team),
        json={"model": "gpt-4o-mini",
              "messages": [{"role": "user", "content": "hi"}],
              "prompt": {"name": "missing-prompt", "variables": {}}},
    )
    assert resp.status_code == 404
    assert "prompt not found" in resp.json()["error"]["message"]


# ------------------------------------------------------------------
# evaluation runner (background jobs)
# ------------------------------------------------------------------


async def _job_done(job_id):
    async with SessionLocal() as db:
        job = await db.get(EvalJob, job_id)
        return job is not None and job.status in ("done", "failed")


@respx.mock
async def test_eval_compares_prompt_v1_vs_v2(client, onboard):
    """V1 answers correctly, V2 answers wrong: accuracy must reflect that,
    with latency and cost measured per variant."""
    # dataset
    resp = await client.post(
        "/api/eval/datasets", headers=ADMIN_HEADERS,
        json={"name": "math", "items": [
            {"input": "What is 2+2? Answer with just the number.", "expected_output": "4"},
            {"input": "What is 3+3? Answer with just the number.", "expected_output": "6"},
        ]},
    )
    dataset_id = resp.json()["dataset_id"]

    # prompt with two versions that produce different model behaviour
    resp = await client.post(
        "/api/prompts", headers=ADMIN_HEADERS,
        json={"name": "mathprompt", "template": "Answer correctly. [MARKER-V1]"},
    )
    prompt_id = resp.json()["prompt_id"]
    await client.post(
        "/api/prompts/mathprompt/versions", headers=ADMIN_HEADERS,
        json={"template": "Answer with the wrong number. [MARKER-V2]"},
    )

    def eval_respond(request):
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        question = body["messages"][-1]["content"]
        if "MARKER-V1" in system:
            answer = "4" if "2+2" in question else "6"
        else:
            answer = "5" if "2+2" in question else "7"
        return openai_response(f"The answer is {answer}.")

    respx.post(OPENAI_CHAT_URL).mock(side_effect=eval_respond)

    team = await onboard()
    resp = await client.post(
        "/api/eval/jobs", headers=ADMIN_HEADERS,
        json={"dataset_id": dataset_id, "compare_type": "prompt_versions",
              "prompt_id": prompt_id, "versions": [1, 2],
              "model": "gpt-4o-mini", "api_key": team["api_key"]},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    assert await poll_until(lambda: _job_done(job_id)), "eval job did not finish"

    async with SessionLocal() as db:
        job = await db.get(EvalJob, job_id)
        assert job.status == "done", job.error
        rows = (await db.execute(
            select(EvalResult).where(EvalResult.job_id == job_id)
        )).scalars().all()

    assert len(rows) == 4  # 2 versions x 2 items
    v1_rows = [r for r in rows if r.prompt_version == 1]
    v2_rows = [r for r in rows if r.prompt_version == 2]
    assert len(v1_rows) == 2 and len(v2_rows) == 2
    assert all(r.correct for r in v1_rows)       # V1 accurate
    assert not any(r.correct for r in v2_rows)    # V2 wrong
    for row in rows:
        assert row.latency_ms > 0                 # latency measured
        assert row.cost_inr >= 0                   # cost measured
        assert row.output


@respx.mock
async def test_eval_compares_two_models(client, onboard):
    """Same dataset through two models: accuracy/latency/cost per model."""
    resp = await client.post(
        "/api/eval/datasets", headers=ADMIN_HEADERS,
        json={"name": "single", "items": [
            {"input": "What is 2+2? Answer with just the number.", "expected_output": "4"},
        ]},
    )
    dataset_id = resp.json()["dataset_id"]

    respx.post(OPENAI_CHAT_URL).mock(return_value=openai_response("4"))
    respx.post(ANTHROPIC_URL).mock(return_value=anthropic_response("5"))

    team = await onboard()
    resp = await client.post(
        "/api/eval/jobs", headers=ADMIN_HEADERS,
        json={"dataset_id": dataset_id, "compare_type": "models",
              "models": ["gpt-4o-mini", "claude-3-5-haiku-latest"],
              "api_key": team["api_key"]},
    )
    job_id = resp.json()["job_id"]

    assert await poll_until(lambda: _job_done(job_id)), "eval job did not finish"

    async with SessionLocal() as db:
        job = await db.get(EvalJob, job_id)
        assert job.status == "done", job.error
        rows = (await db.execute(
            select(EvalResult).where(EvalResult.job_id == job_id)
        )).scalars().all()

    assert len(rows) == 2
    models = {r.model for r in rows}
    assert models == {"gpt-4o-mini", "claude-3-5-haiku-latest"}
    by_model = {r.model: r for r in rows}
    assert by_model["gpt-4o-mini"].correct is True       # answered "4"
    assert by_model["claude-3-5-haiku-latest"].correct is False  # answered "5"
    assert all(r.latency_ms > 0 for r in rows)


async def test_eval_job_unknown_dataset_404(client):
    resp = await client.post(
        "/api/eval/jobs", headers=ADMIN_HEADERS,
        json={"dataset_id": 999999, "compare_type": "models"},
    )
    assert resp.status_code == 404
