"""M1/M3/M4/M5: the OpenAI-compatible gateway endpoint.

POST /v1/chat/completions — auth, rate limit, budget, guardrails, prompt
registry, semantic cache, routing with fallback, JSON repair, usage
accounting and async tracing, for both streaming and non-streaming calls.
"""
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.semantic_cache import semantic_cache
from app.config import estimate_cost_inr, settings
from app.database import get_db
from app.guardrails import guardrails
from app.gateway.limits import limits
from app.models import ApiKey, Team
from app.prompts import registry as prompt_registry
from app.routing.router import AllProvidersFailedError, parse_chaos_header, router
from app.schemas import (ChatCompletionChunk, ChatCompletionRequest,
                         ChatCompletionResponse, Choice, ChoiceMessage,
                         ChunkChoice, DeltaMessage, Usage)
from app.tracing.tracer import trace_queue

logger = logging.getLogger("tomato.gateway")

router_api = APIRouter()


def _hash_key(api_key: str) -> str:
    import hashlib

    return hashlib.sha256(api_key.encode()).hexdigest()


async def get_team(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-Api-Key"),
    db: AsyncSession = Depends(get_db),
) -> Team:
    """Per-team API key auth: Authorization: Bearer <key> or X-Api-Key: <key>."""
    key = None
    if authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    elif x_api_key:
        key = x_api_key.strip()
    if not key:
        raise HTTPException(status_code=401, detail="missing API key")

    result = await db.execute(
        select(ApiKey).where(ApiKey.key_hash == _hash_key(key), ApiKey.active.is_(True))
    )
    api_key_row = result.scalar_one_or_none()
    if api_key_row is None:
        raise HTTPException(status_code=401, detail="invalid API key")
    team = await db.get(Team, api_key_row.team_id)
    if team is None:
        raise HTTPException(status_code=401, detail="invalid API key")
    return team


@dataclass
class ChatOutcome:
    status_code: int = 200
    payload: dict = field(default_factory=dict)
    request_id: str = ""
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    fallback_used: bool = False
    error: str = ""


def _error_payload(message: str, err_type: str, **extra) -> dict:
    err = {"message": message, "type": err_type}
    err.update(extra)
    return {"error": err}


async def _prepare_messages(
    db: AsyncSession, body: ChatCompletionRequest, team: Team
) -> tuple[list[dict], str, Optional[str]]:
    """Redact, resolve prompt-registry template. Returns
    (messages, prompt_version_label, error_message)."""
    messages = [m.model_dump(exclude_none=True) for m in body.messages]

    # blocked topics first — refuse before any provider work
    try:
        guardrails.check_blocked_topics(messages, team.blocked_topics or [])
    except guardrails.BlockedTopicError as exc:
        return messages, "", f"blocked topic: {exc.topic}"

    # redact PII before anything leaves the gateway or gets stored
    messages = guardrails.redact_messages(messages)

    prompt_label = ""
    if body.prompt is not None:
        try:
            prompt = await prompt_registry.get_prompt(db, body.prompt.name)
            version = await prompt_registry.get_version(db, prompt, body.prompt.version)
        except prompt_registry.PromptNotFoundError:
            return messages, "", f"prompt not found: {body.prompt.name}"
        rendered = prompt_registry.render(version.template, body.prompt.variables)
        messages = [{"role": "system", "content": rendered}] + messages
        prompt_label = f"{prompt.name}:v{version.version}"
    return messages, prompt_label, None


async def execute_chat(
    body: ChatCompletionRequest,
    team: Team,
    db: AsyncSession,
    chaos_providers: Optional[set[str]] = None,
    use_cache: bool = True,
) -> ChatOutcome:
    """Full non-streaming pipeline. Also used by the evaluation runner."""
    request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    outcome = ChatOutcome(request_id=request_id)
    start = time.monotonic()

    messages, prompt_label, err = await _prepare_messages(db, body, team)
    if err:
        outcome.status_code = 400 if err.startswith("blocked") else 404
        outcome.error = err
        outcome.payload = _error_payload(err, "invalid_request_error")
        return outcome

    # --- semantic cache (never for tool calls or schema-validated output) ---
    cacheable = use_cache and body.tools is None and body.json_schema is None
    cached = None
    if cacheable:
        cached = await semantic_cache.lookup(
            team.id, body.model, prompt_label, messages
        )
    if cached is not None:
        outcome.cache_hit = True
        outcome.provider = "cache"
        outcome.model = body.model
        outcome.payload = _completion_payload(
            request_id, body.model, cached.get("content"),
            cached.get("tool_calls") or [], cached.get("finish_reason", "stop"), 0, 0,
        )
        outcome.latency_ms = (time.monotonic() - start) * 1000
        return outcome

    # --- routing + provider execution with fallback ---
    execution_messages = list(messages)
    attempt_count = 0
    while True:
        try:
            exec_result = await router.execute(
                requested_model=body.model,
                messages=execution_messages,
                team_strategy=team.routing_strategy,
                chaos_providers=chaos_providers,
                tools=body.tools,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
            )
        except AllProvidersFailedError as exc:
            outcome.status_code = 502
            outcome.error = str(exc)
            outcome.payload = _error_payload(
                "all providers failed", "api_error", details=str(exc)
            )
            outcome.latency_ms = (time.monotonic() - start) * 1000
            return outcome

        result = exec_result.result
        outcome.provider = exec_result.provider
        outcome.model = exec_result.model
        outcome.fallback_used = exec_result.fallback_used
        outcome.input_tokens = result.input_tokens
        outcome.output_tokens = result.output_tokens
        outcome.cost_inr = estimate_cost_inr(
            exec_result.model, result.input_tokens, result.output_tokens
        )

        # --- JSON-schema validation with ONE repair retry ---
        if body.json_schema is not None and attempt_count == 0:
            _, validation_error = guardrails.validate_json(
                result.content, body.json_schema
            )
            if validation_error is not None:
                attempt_count += 1
                repaired = guardrails.repair_messages(
                    messages, validation_error, body.json_schema
                )
                repaired = [
                    {**m, "content": result.content}
                    if m.get("content") == "__LAST_MODEL_OUTPUT__"
                    else m
                    for m in repaired
                ]
                execution_messages = repaired
                logger.info("json repair retry for request %s", request_id)
                continue
        break

    if body.json_schema is not None:
        obj, validation_error = guardrails.validate_json(result.content, body.json_schema)
        if validation_error is not None:
            outcome.status_code = 422
            outcome.error = f"json validation failed: {validation_error}"
            outcome.payload = _error_payload(outcome.error, "json_validation_error")
            outcome.latency_ms = (time.monotonic() - start) * 1000
            return outcome

    outcome.payload = _completion_payload(
        request_id, exec_result.model, result.content, result.tool_calls,
        result.finish_reason, result.input_tokens, result.output_tokens,
    )
    outcome.latency_ms = (time.monotonic() - start) * 1000

    if cacheable:
        await semantic_cache.store(
            team.id, body.model, prompt_label, messages,
            {"content": result.content, "tool_calls": result.tool_calls,
             "finish_reason": result.finish_reason},
        )
    return outcome


def _completion_payload(request_id, model, content, tool_calls, finish_reason,
                        input_tokens, output_tokens) -> dict:
    response = ChatCompletionResponse(
        id=request_id,
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChoiceMessage(
                    content=content, tool_calls=tool_calls or None
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )
    return response.model_dump(exclude_none=True)


def _record_trace(team: Team, outcome: ChatOutcome, route: str, status_code: int = 200) -> None:
    """Async, never-blocking trace enqueue (M7)."""
    trace_queue.record(
        request_id=outcome.request_id,
        team_id=team.id,
        team_name=team.name,
        route=route,
        provider=outcome.provider,
        model=outcome.model,
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        cost_inr=outcome.cost_inr,
        latency_ms=round(outcome.latency_ms, 2),
        cache_hit=outcome.cache_hit,
        fallback_used=outcome.fallback_used,
        error=outcome.error,
        status_code=status_code,
        usage_record=outcome.provider not in ("", "cache"),
    )


@router_api.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    team: Team = Depends(get_team),
    db: AsyncSession = Depends(get_db),
    x_tomato_chaos: Optional[str] = Header(None),
):
    chaos = parse_chaos_header(x_tomato_chaos)
    request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    # --- rate limit (M3) ---
    allowed, reset_in = await limits.check_rpm(team.id, team.rpm)
    if not allowed:
        payload = _error_payload(
            f"rate limit exceeded: {team.rpm} requests/minute",
            "rate_limit_error", retry_after=round(reset_in, 1),
        )
        return JSONResponse(status_code=429, content=payload,
                            headers={"Retry-After": str(int(reset_in) + 1)})

    # --- budget check (M3) ---
    budget = await limits.budget_status(team.id, team.budget_inr, team.token_budget)
    if budget["budget_exceeded"] or budget["token_budget_exceeded"]:
        reason = ("rupee budget exhausted" if budget["budget_exceeded"]
                  else "token budget exhausted")
        payload = _error_payload(
            f"{reason} for team {team.name}", "budget_exceeded", **budget)
        return JSONResponse(status_code=429, content=payload)

    if body.stream:
        return await _stream_response(body, team, db, chaos, request_id)

    outcome = await execute_chat(body, team, db, chaos_providers=chaos)
    # --- usage accounting (Redis counters; persisted by the trace worker) ---
    if outcome.provider not in ("", "cache"):
        await limits.add_spend_inr(team.id, outcome.cost_inr)
        await limits.add_tokens(team.id, outcome.input_tokens + outcome.output_tokens)

    _record_trace(team, outcome, route=team.routing_strategy,
                  status_code=outcome.status_code)

    headers = {
        "X-Tomato-Request-Id": outcome.request_id,
        "X-Tomato-Provider": outcome.provider,
        "X-Tomato-Model": outcome.model,
        "X-Tomato-Cache": "hit" if outcome.cache_hit else "miss",
        "X-Tomato-Fallback": "true" if outcome.fallback_used else "false",
        "X-Tomato-Latency-Ms": str(round(outcome.latency_ms, 2)),
        "X-Tomato-Cost-Inr": str(outcome.cost_inr),
    }
    return JSONResponse(status_code=outcome.status_code,
                         content=outcome.payload, headers=headers)


async def _stream_response(body, team, db, chaos, request_id):
    """SSE streaming path with the same guardrails; traces recorded after
    the stream finishes so the user request is never blocked."""
    messages, prompt_label, err = await _prepare_messages(db, body, team)
    if err:
        status = 400 if err.startswith("blocked") else 404
        return JSONResponse(status_code=status,
                             content=_error_payload(err, "invalid_request_error"))

    async def generate():
        start = time.monotonic()
        provider_name = model = ""
        fallback_used = False
        input_tokens = output_tokens = 0
        content_parts: list[str] = []
        tool_calls: list[dict] = []
        error = ""
        status_code = 200
        first = True
        try:
            async for provider_name, model, chunk, fb, attempts in router.stream_execute(
                requested_model=body.model,
                messages=messages,
                team_strategy=team.routing_strategy,
                chaos_providers=chaos,
                tools=body.tools,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
            ):
                fallback_used = fallback_used or fb
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
                usage = chunk.get("usage")
                if usage:
                    input_tokens = int(usage.get("prompt_tokens", input_tokens))
                    output_tokens = int(usage.get("completion_tokens", output_tokens))
                if choice.get("finish_reason") or delta or chunk.get("usage"):
                    role = "assistant" if first else None
                    first = False
                    sse_chunk = ChatCompletionChunk(
                        id=request_id,
                        model=model,
                        choices=[
                            ChunkChoice(
                                index=0,
                                delta=DeltaMessage(
                                    content=delta.get("content"),
                                    tool_calls=delta.get("tool_calls"),
                                    role=role,
                                ),
                                finish_reason=choice.get("finish_reason"),
                            )
                        ],
                        usage=Usage(
                            prompt_tokens=input_tokens,
                            completion_tokens=output_tokens,
                            total_tokens=input_tokens + output_tokens,
                        ) if usage else None,
                    )
                    yield f"data: {sse_chunk.model_dump_json(exclude_none=True)}\n\n"
            yield "data: [DONE]\n\n"
        except AllProvidersFailedError as exc:
            error = str(exc)
            status_code = 502
            yield f"data: {json.dumps(_error_payload('all providers failed', 'api_error', details=str(exc)))}\n\n"
            yield "data: [DONE]\n\n"

        # post-stream accounting + tracing (never blocks the stream above)
        latency_ms = (time.monotonic() - start) * 1000
        cost_inr = estimate_cost_inr(model, input_tokens, output_tokens)
        if provider_name:
            await limits.add_spend_inr(team.id, cost_inr)
            await limits.add_tokens(team.id, input_tokens + output_tokens)
        outcome = ChatOutcome(
            request_id=request_id, provider=provider_name, model=model,
            input_tokens=input_tokens, output_tokens=output_tokens,
            cost_inr=cost_inr, latency_ms=latency_ms,
            fallback_used=fallback_used, error=error,
        )
        _record_trace(team, outcome, route=team.routing_strategy,
                      status_code=status_code)

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"X-Tomato-Request-Id": request_id,
                                      "Cache-Control": "no-cache"})
