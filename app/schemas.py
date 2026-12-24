"""Pydantic schemas. Chat objects are OpenAI-compatible."""
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def now_ts() -> int:
    return int(time.time())


class ChatMessage(BaseModel):
    role: str = "user"
    content: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[list[dict]] = None  # assistant messages with tool calls
    tool_call_id: Optional[str] = None       # role=tool results


class PromptRef(BaseModel):
    """Optional prompt-registry reference on a chat request."""
    name: str
    version: Optional[int] = None  # None -> active version
    variables: dict[str, Any] = Field(default_factory=dict)


class ChatCompletionRequest(BaseModel):
    model: str = "auto"  # exact model, "auto" or unknown -> team policy
    messages: list[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    tools: Optional[list[dict]] = None
    tool_choice: Optional[Any] = None
    response_format: Optional[dict] = None
    # Tomato extensions (ignored by stock OpenAI clients)
    json_schema: Optional[dict] = None       # M5: JSON-schema validation + repair
    prompt: Optional[PromptRef] = None       # M6: versioned prompt reference


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    role: str = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None


class Choice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: Optional[str] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=now_ts)
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[list[dict]] = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=now_ts)
    model: str
    choices: list[ChunkChoice] = Field(default_factory=list)
    usage: Optional[Usage] = None


# --- control plane ---

class TeamOnboardRequest(BaseModel):
    """Body of POST /api/eval/team (all fields optional)."""
    name: Optional[str] = None
    rpm: int = 60
    budget_inr: float = 500
    blocked_topics: list[str] = Field(default_factory=list)
    routing_strategy: Literal["cheapest", "fastest", "best"] = "cheapest"


class TeamOnboardResponse(BaseModel):
    api_key: str
    team_id: int
    team_name: str


class PromptCreateRequest(BaseModel):
    name: str
    template: str
    description: str = ""


class PromptVersionCreateRequest(BaseModel):
    template: str


class PromptPromoteRequest(BaseModel):
    version: int


class EvalItemIn(BaseModel):
    input: str
    expected_output: str = ""
    variables: dict[str, Any] = Field(default_factory=dict)


class EvalDatasetCreateRequest(BaseModel):
    name: str
    items: list[EvalItemIn]


class EvalJobCreateRequest(BaseModel):
    dataset_id: int
    compare_type: Literal["prompt_versions", "models"] = "prompt_versions"
    model: str = "auto"
    models: list[str] = Field(default_factory=lambda: ["gpt-4o-mini", "claude-3-5-haiku-latest"])
    prompt_id: Optional[int] = None
    versions: list[int] = Field(default_factory=lambda: [1, 2])
    api_key: Optional[str] = None  # key used for gateway calls during eval
