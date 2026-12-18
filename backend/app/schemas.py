"""What the page may send to the API."""
from typing import Literal

from pydantic import BaseModel, Field

from .config import DEFAULT_PROVIDER, PROVIDERS


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000, pattern=r"\S")
    history: list[Message] = Field(default=[], max_length=20)  # the page remembers the chat, not the server
    provider: Literal[*PROVIDERS] = DEFAULT_PROVIDER


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000, pattern=r"\S")
    top_k: int = Field(default=10, ge=1, le=50)
