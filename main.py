"""
============================================
Autozap Agent Service - FastAPI Server
============================================
"""

import os
import sys
import time
import logging
import traceback
import asyncio
import hmac
from contextlib import asynccontextmanager
from functools import lru_cache
from uuid import UUID

# Load .env for local dev
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from fastapi.responses import Response
from pydantic import BaseModel

# ─── Logging ───
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("autozap")

# HTTP client URLs can contain customer data in query parameters.
logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not os.environ.get("AGENT_SECRET"):
        logger.error("AGENT_SECRET ausente. Rotas protegidas indisponíveis.")
    yield


def _require_agent_secret(request: Request) -> None:
    agent_secret = os.environ.get("AGENT_SECRET")
    if not agent_secret:
        raise HTTPException(status_code=503, detail="service_unavailable")

    headers = request.headers.getlist("authorization")
    auth = headers[0] if len(headers) == 1 else ""
    scheme, _, token = auth.partition(" ")
    if (
        scheme.lower() != "bearer"
        or not token
        or any(char.isspace() for char in token)
        or not hmac.compare_digest(token.encode(), agent_secret.encode())
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")


class AgentSecretRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def authenticated(request: Request):
            _require_agent_secret(request)
            return await handler(request)

        return authenticated


app = FastAPI(title="Autozap Agent", version="1.0.0", lifespan=lifespan)
protected = APIRouter(route_class=AgentSecretRoute)

# ─── Models ───
class ProcessRequest(BaseModel):
    lead_id: str
    chat_id: str | None = None
    workspace_id: str
    message: str
    agent_config: dict = {}
    instance_id: str | None = None
    ai_api_key: str | None = None
    ai_model: str | None = None
    knowledge_context: str | None = None


class ProcessResponse(BaseModel):
    response: str | None
    status: str
    tools_used: list[str] = []
    latency_ms: float = 0


# ─── Agent (lazy) ───
_agents: dict = {}
_agent_class = None


def _get_agent_class():
    global _agent_class
    if _agent_class is None:
        logger.info("Importing AutozapAgent...")
        from agent.graph import AutozapAgent
        _agent_class = AutozapAgent
        logger.info("AutozapAgent imported OK")
    return _agent_class


@lru_cache(maxsize=1)
def get_supabase():
    from supabase import create_client

    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])


def _find_lead(lead_id: str, workspace_id: str) -> dict | None:
    try:
        UUID(lead_id)
        UUID(workspace_id)
    except ValueError:
        return None

    result = (
        get_supabase().table("leads")
        .select("name")
        .eq("id", lead_id)
        .eq("workspace_id", workspace_id)
        .limit(1)
        .execute()
    )
    return result.data[0] if result.data else None


def get_agent(ai_api_key=None, ai_model=None):
    AgentClass = _get_agent_class()
    key = f"{ai_api_key or 'env'}:{ai_model or 'default'}"
    if key not in _agents:
        _agents[key] = AgentClass(ai_api_key=ai_api_key, ai_model=ai_model, supabase=get_supabase())
    return _agents[key]


# ─── Routes ───
@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok", "service": "autozap-agent", "version": "1.0.0"}


@protected.post("/transcode/voice")
async def transcode_voice_route(request: Request):
    from agent.voice_transcode import VoiceTranscodeError, transcode_voice

    content_type = (request.headers.get("content-type") or "").lower()
    mime_type = request.headers.get("content-type")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if hasattr(upload, "read"):
            raw = await upload.read()
            mime_type = getattr(upload, "content_type", None) or form.get("mime_type") or mime_type
        else:
            raw = b""
    else:
        raw = await request.body()

    try:
        output = await asyncio.to_thread(transcode_voice, raw, mime_type)
    except VoiceTranscodeError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    return Response(content=output, media_type="audio/ogg")


@protected.post("/process", response_model=ProcessResponse)
async def process_message(req: ProcessRequest):
    start = time.time()
    try:
        lead = await asyncio.to_thread(_find_lead, req.lead_id, req.workspace_id)
    except Exception as exc:
        _log_process_error(req, exc)
        raise HTTPException(status_code=500, detail="internal_error") from None
    if lead is None:
        raise HTTPException(status_code=404, detail="lead_not_found")

    try:
        from langsmith import tracing_context

        # Traces capture prompts and tool data even when the executor is quiet.
        with tracing_context(enabled=False):
            agent_instance = get_agent(req.ai_api_key, req.ai_model)
            result = await agent_instance.process(
                lead_id=req.lead_id,
                chat_id=req.chat_id,
                workspace_id=req.workspace_id,
                message=req.message,
                agent_config=req.agent_config,
                instance_id=req.instance_id,
                edge_knowledge_context=req.knowledge_context,
                lead_name=lead.get("name"),
            )
        ms = (time.time() - start) * 1000
        logger.info("lead=%r %.0fms", req.lead_id[:8], ms)
        return ProcessResponse(
            response=result.get("response"),
            status=result.get("status", "success"),
            tools_used=result.get("tools_used", []),
            latency_ms=round(ms, 1),
        )
    except Exception as exc:
        _log_process_error(req, exc)
        raise HTTPException(status_code=500, detail="internal_error") from None


def _log_process_error(req: ProcessRequest, exc: Exception):
    # Exception messages from dependencies may contain conversation text.
    frames = traceback.extract_tb(exc.__traceback__)
    logger.error(
        "/process lead=%r workspace=%r %s\n%s",
        req.lead_id[:8],
        req.workspace_id[:8],
        type(exc).__name__,
        "\n".join(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}' for frame in frames),
    )


app.include_router(protected)


# ─── Startup ───
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Starting on port {port}")
    uvicorn.run("main:app", host="0.0.0.0", port=port)
