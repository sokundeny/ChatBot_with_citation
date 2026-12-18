"""API used by the Vue page."""
import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from ..config import PROVIDERS, read_api_key
from ..schemas import ChatRequest, SearchRequest
from ..services.chatbot import Chatbot
from ..services.llm import LLMError

router = APIRouter(prefix="/api")


@router.get("/providers")
def providers():
    return [{"name": name, "model": settings["model"], "ready": read_api_key(settings["key_name"]) is not None}
            for name, settings in PROVIDERS.items()]


@router.post("/search")
def search(body: SearchRequest, request: Request):
    """Hybrid search only, without the LLM: the best passages for a query."""
    return request.app.state.searcher.search(body.query.strip(), top_k=body.top_k)


@router.post("/chat")
def chat(body: ChatRequest, request: Request):
    """Stream the events of Chatbot.stream, one JSON object per line. Problems arrive as an "error" event."""
    state = request.app.state

    def events():
        try:
            history = [message.model_dump() for message in body.history]
            chatbot = Chatbot(state.searcher, state.make_llm(body.provider), history=history)
            for event in chatbot.stream(body.question.strip()):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except LLMError as error:
            yield json.dumps({"type": "error", "message": str(error)}, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")
