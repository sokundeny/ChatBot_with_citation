"""Web server: the API and the built Vue page. Run from the project folder:

    python -m uvicorn app.main:app --app-dir backend

Then open http://localhost:8000. Only this computer can open it, so nobody else can use up your API key.
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .config import PAGE_FOLDER, search_backend
from .services.llm import OnlineLLM


def make_searcher():
    """SEARCH_BACKEND in .env chooses where the indexes are: "files" (default) or "qdrant"."""
    if search_backend() == "qdrant":
        from .services.qdrant_search import QdrantSearcher
        return QdrantSearcher.from_settings()
    from .services.hybrid_search import HybridSearcher
    return HybridSearcher.from_files()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the indexes and the embedding model once, before the first question."""
    if app.state.searcher is None:
        app.state.searcher = make_searcher()
        app.state.searcher.search("warm up", top_k=1)
    yield


def create_app(searcher=None, make_llm=OnlineLLM, page_folder: Path = PAGE_FOLDER) -> FastAPI:
    """Tests pass their own searcher and LLM; the real ones are used by default."""
    app = FastAPI(title="ChatCite", lifespan=lifespan)
    app.state.searcher = searcher
    app.state.make_llm = make_llm
    app.include_router(router)
    if page_folder.exists():
        app.mount("/", StaticFiles(directory=page_folder, html=True))
    else:
        print("[!] The page is not built yet. Run: cd frontend; npm install; npm run build")
    return app


app = create_app()
