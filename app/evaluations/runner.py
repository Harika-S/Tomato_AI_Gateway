"""M6: background evaluation runner.

Compares prompt V1 vs V2 (same model) and two models (same prompt),
measuring accuracy, latency and cost per variant through the real gateway
pipeline (so routing, guardrails and tracing all apply).
"""
import asyncio
import logging
from datetime import datetime, timezone

from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.gateway.api import execute_chat
from app.models import (ApiKey, EvalItem, EvalJob, EvalResult, Prompt, Team)
from app.schemas import ChatCompletionRequest, ChatMessage, PromptRef

logger = logging.getLogger("tomato.evaluations")


def _hash_key(api_key: str) -> str:
    import hashlib

    return hashlib.sha256(api_key.encode()).hexdigest()


def _is_correct(expected: str, output: str) -> bool:
    if not expected:
        return True  # no ground truth -> count non-errors as correct
    return expected.strip().lower() in (output or "").strip().lower()


async def _eval_team_and_key(db, api_key: str) -> Team:
    result = await db.execute(
        select(ApiKey).where(ApiKey.key_hash == _hash_key(api_key))
    )
    key_row = result.scalar_one_or_none()
    if key_row is None:
        raise RuntimeError("eval API key not found")
    team = await db.get(Team, key_row.team_id)
    if team is None:
        raise RuntimeError("eval team not found")
    return team


async def _run_variant(
    job: EvalJob,
    db,
    team: Team,
    item: EvalItem,
    model: str,
    prompt_ref: PromptRef | None,
) -> EvalResult:
    body = ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content=item.input)],
        prompt=prompt_ref,
    )
    outcome = await execute_chat(body, team, db, use_cache=False)
    content = ""
    if outcome.status_code == 200:
        try:
            content = outcome.payload["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError):
            content = ""
    return EvalResult(
        job_id=job.id,
        item_id=item.id,
        model=outcome.model or model,
        prompt_version=prompt_ref.version if prompt_ref else 0,
        output=content,
        correct=_is_correct(item.expected_output, content) and outcome.status_code == 200,
        latency_ms=outcome.latency_ms,
        cost_inr=outcome.cost_inr,
    )


async def run_eval_job(job_id: int) -> None:
    """Runs an eval job to completion in the background."""
    async with SessionLocal() as db:
        job = await db.get(EvalJob, job_id)
        if job is None:
            logger.error("eval job %s not found", job_id)
            return
        job.status = "running"
        await db.commit()
        try:
            config = job.config or {}
            api_key = config.get("api_key")
            team = await _eval_team_and_key(db, api_key)

            items = (
                (await db.execute(
                    select(EvalItem).where(EvalItem.dataset_id == job.dataset_id)
                )).scalars().all()
            )

            jobs: list[EvalResult] = []
            if job.compare_type == "prompt_versions":
                prompt_id = config.get("prompt_id")
                prompt = await db.get(Prompt, prompt_id) if prompt_id else None
                versions = config.get("versions") or [1, 2]
                for version in versions:
                    for item in items:
                        ref = PromptRef(
                            name=prompt.name if prompt else "eval",
                            version=version,
                            variables=item.variables or {},
                        )
                        jobs.append(await _run_variant(
                            job, db, team, item, config.get("model", "auto"), ref
                        ))
            else:  # models comparison
                for model in config.get("models") or []:
                    for item in items:
                        jobs.append(await _run_variant(job, db, team, item, model, None))

            for row in jobs:
                db.add(row)
            job.status = "done"
            job.finished_at = datetime.now(timezone.utc)
            await db.commit()
            logger.info("eval job %s done: %s results", job_id, len(jobs))
        except Exception as exc:
            logger.exception("eval job %s failed", job_id)
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = datetime.now(timezone.utc)
            await db.commit()
