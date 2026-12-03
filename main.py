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
import hashlib
import hmac
import json
from collections import OrderedDict
from contextlib import asynccontextmanager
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
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from agent.database import get_supabase, run_sync_db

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
async def lifespan(app: FastAPI):
    app.state.voice_slots = asyncio.Semaphore(2)
    if not os.environ.get("AGENT_SECRET"):
        logger.error("AGENT_SECRET ausente. Rotas protegidas indisponíveis.")
    try:
        yield
    finally:
        from agent.memory import drain_compression_tasks
        from agent.rag import close_embedding_client

        try:
            await drain_compression_tasks()
        finally:
            await close_embedding_client()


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

# Worst case: 0.25 s slot wait + 3 s upload + 2 s probe + 10 s encode + 2 s post-probe = 17.25 s.
VOICE_SLOT_WAIT_SECONDS = 0.25
VOICE_READ_TIMEOUT_SECONDS = 3
# Also used by ASGI transports that do not run the lifespan.
app.state.voice_slots = asyncio.Semaphore(2)


# ─── Models ───
class ProcessRequest(BaseModel):
    lead_id: str
    chat_id: str | None = None
    workspace_id: str
    message: str
    operation_id: str | None = None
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


PROCESS_RESULT_TTL_SECONDS = 600
PROCESS_RESULT_LIMIT = 1024
_running_processes: dict[tuple[str, str, str], tuple[str, asyncio.Task[ProcessResponse]]] = {}
_process_results: OrderedDict[tuple[str, str, str], tuple[float, str, ProcessResponse]] = OrderedDict()


# ─── Agent (lazy) ───
AGENT_CACHE_LIMIT = 16
_agents = OrderedDict()
_agent_class = None


def _get_agent_class():
    global _agent_class
    if _agent_class is None:
        logger.info("Importing AutozapAgent...")
        from agent.graph import AutozapAgent
        _agent_class = AutozapAgent
        logger.info("AutozapAgent imported OK")
    return _agent_class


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
    api_key = ai_api_key or os.environ.get("AI_API_KEY", "")
    model = ai_model or os.environ.get("AI_MODEL", "gemini-2.5-flash")
    key = hashlib.sha256(json.dumps((api_key, model)).encode()).hexdigest()
    if key in _agents:
        _agents.move_to_end(key)
    else:
        agent_class = _get_agent_class()
        _agents[key] = agent_class(ai_api_key=api_key, ai_model=model, supabase=get_supabase())
        if len(_agents) > AGENT_CACHE_LIMIT:
            _agents.popitem(last=False)
    return _agents[key]


# ─── Routes ───
@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok", "service": "autozap-agent", "version": "1.0.0"}


class VoiceUploadTooLarge(MultiPartException):
    pass


async def _voice_chunks(request: Request, max_bytes: int):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_bytes:
            raise VoiceUploadTooLarge("input exceeds 16 MB")
        yield chunk


async def _read_voice(request: Request, max_bytes: int):
    mime_type = request.headers.get("content-type")
    chunks = _voice_chunks(request, max_bytes)
    if not (mime_type or "").lower().startswith("multipart/form-data"):
        return b"".join([chunk async for chunk in chunks]), mime_type

    # Enforce the byte cap before passing each chunk to the multipart parser.
    form = await MultiPartParser(request.headers, chunks).parse()
    try:
        upload = form.get("file")
        if isinstance(upload, UploadFile):
            declared_mime = form.get("mime_type")
            if not isinstance(declared_mime, str):
                declared_mime = None
            return await upload.read(), upload.content_type or declared_mime or mime_type
        return b"", mime_type
    finally:
        await form.close()


@protected.post("/transcode/voice")
async def transcode_voice_route(request: Request):
    from agent.voice_transcode import MAX_INPUT_BYTES, VoiceTranscodeError, transcode_voice

    def voice_error(status_code: int, message: str):
        return HTTPException(
            status_code=status_code,
            detail={"code": "AZ4_VOICE_TRANSCODE_FAILED", "message": message},
        )

    content_length = request.headers.get("content-length")
    if content_length and content_length.isascii() and content_length.isdecimal():
        size = content_length.lstrip("0") or "0"
        if len(size) > len(str(MAX_INPUT_BYTES)) or int(size) > MAX_INPUT_BYTES:
            raise voice_error(413, "input exceeds 16 MB")

    slots = request.app.state.voice_slots

    def release_slot(task: asyncio.Task):
        slots.release()
        if not task.cancelled():
            task.exception()

    try:
        await asyncio.wait_for(slots.acquire(), timeout=VOICE_SLOT_WAIT_SECONDS)
    except TimeoutError:
        raise voice_error(503, "encoder busy") from None

    encoding = None
    try:
        async with asyncio.timeout(VOICE_READ_TIMEOUT_SECONDS):
            raw, mime_type = await _read_voice(request, MAX_INPUT_BYTES)
        encoding = asyncio.create_task(asyncio.to_thread(transcode_voice, raw, mime_type))
        # A cancelled request must keep its slot until the encoder thread exits.
        encoding.add_done_callback(release_slot)
        output = await asyncio.shield(encoding)
    except VoiceUploadTooLarge:
        raise voice_error(413, "input exceeds 16 MB") from None
    except MultiPartException:
        raise voice_error(400, "invalid multipart upload") from None
    except TimeoutError:
        raise voice_error(408, "upload timeout") from None
    except VoiceTranscodeError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    finally:
        if encoding is None:
            slots.release()
    return Response(content=output, media_type="audio/ogg")


@protected.post("/process", response_model=ProcessResponse)
async def process_message(req: ProcessRequest):
    start = time.time()
    try:
        lead = await run_sync_db(_find_lead, req.lead_id, req.workspace_id)
    except Exception as exc:
        _log_process_error(req, exc)
        raise HTTPException(status_code=500, detail="internal_error") from None
    if lead is None:
        raise HTTPException(status_code=404, detail="lead_not_found")

    if req.operation_id:
        key = (req.workspace_id, "operation", req.operation_id)
    else:
        payload = json.dumps((req.workspace_id, req.lead_id, req.chat_id, req.message))
        key = (req.workspace_id, "message", hashlib.sha256(payload.encode()).hexdigest())

    now = time.monotonic()
    while _process_results and next(iter(_process_results.values()))[0] <= now:
        _process_results.popitem(last=False)
    cached = _process_results.get(key)
    if cached is not None:
        if cached[1] != req.lead_id:
            raise HTTPException(status_code=409, detail="operation_lead_mismatch")
        return cached[2]

    running = _running_processes.get(key)
    if running is not None and not running[1].done():
        if running[0] != req.lead_id:
            raise HTTPException(status_code=409, detail="operation_lead_mismatch")
        task = running[1]
    else:
        async def run() -> ProcessResponse:
            result = await _run_process(req, lead, start)
            if req.operation_id and result.status in {"success", "ai_paused", "no_reply"}:
                _process_results[key] = (
                    time.monotonic() + PROCESS_RESULT_TTL_SECONDS, req.lead_id, result,
                )
                if len(_process_results) > PROCESS_RESULT_LIMIT:
                    _process_results.popitem(last=False)
            return result

        def forget(finished: asyncio.Task[ProcessResponse]) -> None:
            if _running_processes.get(key) == (req.lead_id, finished):
                _running_processes.pop(key)
            if not finished.cancelled():
                finished.exception()  # The client may have disconnected.

        task = asyncio.create_task(run())
        _running_processes[key] = (req.lead_id, task)
        task.add_done_callback(forget)
    return await asyncio.shield(task)


async def _run_process(req: ProcessRequest, lead: dict, start: float) -> ProcessResponse:
    try:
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
