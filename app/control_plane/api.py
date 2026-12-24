"""Control plane: team onboarding, provider listing, prompt registry,
evaluation jobs and gateway metrics.

Exact contracts required by the spec:
  POST /api/eval/team      -> {"api_key": "..."}
  GET  /api/eval/providers -> {"providers": [...]}"""
import asyncio
import hashlib
import logging
import secrets
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.semantic_cache import semantic_cache
from app.config import settings
from app.database import get_db
from app.evaluations.runner import run_eval_job
from app.models import (ApiKey, EvalDataset, EvalItem, EvalJob,
                        EvalResult, Prompt, Team)
from app.prompts import registry as prompt_registry
from app.routing.router import router as model_router
from app.schemas import (EvalDatasetCreateRequest, EvalJobCreateRequest,
                         PromptCreateRequest, PromptPromoteRequest,
                         PromptVersionCreateRequest, TeamOnboardRequest)

logger = logging.getLogger("tomato.control_plane")

router = APIRouter(prefix="/api")


def _hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def require_admin(x_admin_key: Optional[str] = Header(None)) -> None:
    """Admin endpoints are protected by X-Admin-Key. Team onboarding
    (/api/eval/team) intentionally stays open per the API contract."""
    if not x_admin_key or x_admin_key != settings.admin_key:
        raise HTTPException(status_code=401, detail="invalid admin key")


# ---------------------------------------------------------------- teams


@router.post("/eval/team")
async def onboard_team(body: TeamOnboardRequest, db: AsyncSession = Depends(get_db)):
    """Onboard a team and mint its API key.

    Body: {"rpm": 60, "budget_inr": 500, "blocked_topics": []} (all optional).
    Returns: {"api_key": "..."} plus team identifiers.
    """
    name = body.name or f"team-{secrets.token_hex(4)}"
    team = Team(
        name=name,
        routing_strategy=body.routing_strategy,
        rpm=body.rpm,
        budget_inr=body.budget_inr,
        blocked_topics=body.blocked_topics,
        token_budget=settings.default_token_budget,
    )
    db.add(team)
    await db.flush()

    raw_key = f"tmt_{secrets.token_urlsafe(24)}"
    db.add(ApiKey(
        team_id=team.id,
        key_hash=_hash_key(raw_key),
        key_prefix=raw_key[:8],
    ))
    return {"api_key": raw_key, "team_id": team.id, "team_name": team.name}


@router.get("/eval/providers")
async def list_providers():
    """Return the registered provider names."""
    return {"providers": sorted(model_router.providers.keys())}


# ---------------------------------------------------------------- prompts


@router.post("/prompts", dependencies=[Depends(require_admin)])
async def create_prompt(body: PromptCreateRequest, db: AsyncSession = Depends(get_db)):
    prompt = await prompt_registry.create_prompt(
        db, body.name, body.template, body.description
    )
    return {"prompt_id": prompt.id, "name": prompt.name, "versions": [1]}


@router.get("/prompts", dependencies=[Depends(require_admin)])
async def list_prompts(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Prompt))
    return {
        "prompts": [
            {"id": p.id, "name": p.name, "description": p.description,
             "active_version_id": p.active_version_id}
            for p in result.scalars()
        ]
    }


@router.get("/prompts/{name}", dependencies=[Depends(require_admin)])
async def get_prompt(name: str, db: AsyncSession = Depends(get_db)):
    try:
        prompt = await prompt_registry.get_prompt(db, name)
    except prompt_registry.PromptNotFoundError:
        raise HTTPException(status_code=404, detail=f"prompt {name} not found")
    result = await db.execute(
        select(prompt_registry.PromptVersion)
        .where(prompt_registry.PromptVersion.prompt_id == prompt.id)
        .order_by(prompt_registry.PromptVersion.version)
    )
    return {
        "name": prompt.name,
        "description": prompt.description,
        "active_version_id": prompt.active_version_id,
        "versions": [
            {"version": v.version, "is_active": v.is_active,
             "template": v.template, "created_at": v.created_at.isoformat()}
            for v in result.scalars()
        ],
    }


@router.post("/prompts/{name}/versions", dependencies=[Depends(require_admin)])
async def add_prompt_version(
    name: str, body: PromptVersionCreateRequest, db: AsyncSession = Depends(get_db)
):
    try:
        prompt = await prompt_registry.get_prompt(db, name)
    except prompt_registry.PromptNotFoundError:
        raise HTTPException(status_code=404, detail=f"prompt {name} not found")
    version = await prompt_registry.add_version(db, prompt.id, body.template)
    return {"name": prompt.name, "version": version.version}


@router.post("/prompts/{name}/promote", dependencies=[Depends(require_admin)])
async def promote_prompt(
    name: str, body: PromptPromoteRequest, db: AsyncSession = Depends(get_db)
):
    """Promote a prompt version to active — no redeploy needed."""
    try:
        prompt = await prompt_registry.get_prompt(db, name)
        version = await prompt_registry.promote_version(db, prompt, body.version)
    except prompt_registry.PromptNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"name": prompt.name, "promoted_version": version.version}


# ---------------------------------------------------------------- evaluations


@router.post("/eval/datasets", dependencies=[Depends(require_admin)])
async def create_eval_dataset(
    body: EvalDatasetCreateRequest, db: AsyncSession = Depends(get_db)
):
    dataset = EvalDataset(name=body.name)
    db.add(dataset)
    await db.flush()
    for item in body.items:
        db.add(EvalItem(
            dataset_id=dataset.id, input=item.input,
            expected_output=item.expected_output, variables=item.variables,
        ))
    return {"dataset_id": dataset.id, "name": dataset.name, "items": len(body.items)}


async def _ensure_eval_team(db: AsyncSession) -> str:
    """Create (or reuse) the internal eval team and return its API key."""
    result = await db.execute(select(Team).where(Team.name == "tomato-eval-runner"))
    team = result.scalar_one_or_none()
    if team is None:
        team = Team(
            name="tomato-eval-runner", routing_strategy="cheapest",
            rpm=10_000, budget_inr=1_000_000.0,
            blocked_topics=[], token_budget=100_000_000,
        )
        db.add(team)
        await db.flush()
    raw_key = f"tmt_{secrets.token_urlsafe(24)}"
    db.add(ApiKey(team_id=team.id, key_hash=_hash_key(raw_key), key_prefix=raw_key[:8]))
    return raw_key


@router.post("/eval/jobs", dependencies=[Depends(require_admin)])
async def create_eval_job(
    body: EvalJobCreateRequest, db: AsyncSession = Depends(get_db)
):
    """Create an evaluation job; it runs in the background (asyncio task).
    compare_type: 'prompt_versions' (V1 vs V2) or 'models' (model A vs B)."""
    dataset = await db.get(EvalDataset, body.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="dataset not found")
    api_key = body.api_key or await _ensure_eval_team(db)
    job = EvalJob(
        dataset_id=body.dataset_id,
        compare_type=body.compare_type,
        config={
            "model": body.model,
            "models": body.models,
            "prompt_id": body.prompt_id,
            "versions": body.versions,
            "api_key": api_key,
        },
    )
    db.add(job)
    await db.flush()
    asyncio.create_task(run_eval_job(job.id))
    return {"job_id": job.id, "status": job.status, "compare_type": job.compare_type}


@router.get("/eval/jobs/{job_id}", dependencies=[Depends(require_admin)])
async def get_eval_job(job_id: int, db: AsyncSession = Depends(get_db)):
    job = await db.get(EvalJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    result = await db.execute(
        select(EvalResult).where(EvalResult.job_id == job.id)
    )
    rows = result.scalars().all()
    variants: dict = {}
    for row in rows:
        key = f"model={row.model}|prompt_v{row.prompt_version}"
        v = variants.setdefault(key, {"n": 0, "correct": 0,
                                       "latency_ms_sum": 0.0, "cost_inr_sum": 0.0})
        v["n"] += 1
        v["correct"] += int(row.correct)
        v["latency_ms_sum"] += row.latency_ms
        v["cost_inr_sum"] += row.cost_inr
    summary = {
        key: {
            "accuracy": round(v["correct"] / v["n"], 4),
            "avg_latency_ms": round(v["latency_ms_sum"] / v["n"], 2),
            "avg_cost_inr": round(v["cost_inr_sum"] / v["n"], 6),
            "items": v["n"],
        }
        for key, v in variants.items()
    }
    return {
        "job_id": job.id, "status": job.status, "compare_type": job.compare_type,
        "error": job.error,
        "created_at": job.created_at.isoformat(),
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "results": summary,
    }


# ---------------------------------------------------------------- metrics


@router.get("/metrics")
async def metrics():
    """Live cache / provider health / circuit breaker metrics."""
    return {
        "cache": semantic_cache.metrics(),
        "providers": {
            name: {
                "success_rate": round(model_router.health[name].success_rate, 4),
                "avg_latency_ms": round(model_router.health[name].avg_latency_ms, 2),
                "total_requests": model_router.health[name].total,
                "circuit": model_router.breakers[name].status,
            }
            for name in model_router.providers
        },
    }
