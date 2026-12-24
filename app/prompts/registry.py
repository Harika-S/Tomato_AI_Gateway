"""M6: versioned prompt registry with variables and zero-redeploy promotion."""
import logging
import re
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Prompt, PromptVersion

logger = logging.getLogger("tomato.prompts")

_VAR_RE = re.compile(r"\{\{(\w+)\}\}")


class PromptNotFoundError(Exception):
    pass


def render(template: str, variables: Optional[dict[str, Any]] = None) -> str:
    """Substitute {{var}} placeholders; unknown variables render empty."""
    variables = variables or {}

    def sub(match: re.Match) -> str:
        return str(variables.get(match.group(1), ""))

    return _VAR_RE.sub(sub, template)


async def create_prompt(db: AsyncSession, name: str, template: str, description: str = "") -> Prompt:
    prompt = Prompt(name=name, description=description)
    db.add(prompt)
    await db.flush()
    version = PromptVersion(prompt_id=prompt.id, version=1, template=template, is_active=True)
    db.add(version)
    await db.flush()
    prompt.active_version_id = version.id
    await db.flush()
    return prompt


async def add_version(db: AsyncSession, prompt_id: int, template: str) -> PromptVersion:
    result = await db.execute(
        select(PromptVersion.version).where(PromptVersion.prompt_id == prompt_id)
    )
    existing = [r[0] for r in result.all()]
    next_version = (max(existing) + 1) if existing else 1
    version = PromptVersion(prompt_id=prompt_id, version=next_version, template=template)
    db.add(version)
    await db.flush()
    return version


async def get_prompt(db: AsyncSession, name: str) -> Prompt:
    result = await db.execute(select(Prompt).where(Prompt.name == name))
    prompt = result.scalar_one_or_none()
    if prompt is None:
        raise PromptNotFoundError(name)
    return prompt


async def get_version(
    db: AsyncSession, prompt: Prompt, version: Optional[int] = None
) -> PromptVersion:
    """Return a specific version, or the active one when version is None."""
    if version is not None:
        stmt = select(PromptVersion).where(
            PromptVersion.prompt_id == prompt.id, PromptVersion.version == version
        )
    else:
        stmt = (
            select(PromptVersion)
            .where(PromptVersion.prompt_id == prompt.id)
            .order_by(PromptVersion.version.desc())
        )
        # active version preferred
        if prompt.active_version_id is not None:
            stmt = (
                select(PromptVersion)
                .where(PromptVersion.id == prompt.active_version_id)
            )
    row = (await db.execute(stmt)).scalar_one_or_none()
    if row is None:
        raise PromptNotFoundError(f"version {version} of prompt {prompt.name}")
    return row


async def promote_version(db: AsyncSession, prompt: Prompt, version: int) -> PromptVersion:
    """Promote a version to active — takes effect on the next request,
    no redeploy needed."""
    stmt = select(PromptVersion).where(
        PromptVersion.prompt_id == prompt.id, PromptVersion.version == version
    )
    target = (await db.execute(stmt)).scalar_one_or_none()
    if target is None:
        raise PromptNotFoundError(f"version {version} of prompt {prompt.name}")
    stmt_all = select(PromptVersion).where(PromptVersion.prompt_id == prompt.id)
    for row in (await db.execute(stmt_all)).scalars():
        row.is_active = row.id == target.id
    prompt.active_version_id = target.id
    await db.flush()
    return target
