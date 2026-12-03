from fastapi.testclient import TestClient
import asyncio
import time
import threading

import httpx
import pytest

from agent.voice_transcode import MAX_INPUT_BYTES
from main import app
from test_voice_transcode import HAS_FFMPEG, HAS_FFPROBE, ffmpeg_bytes


AUTH = {"authorization": "Bearer secret"}


def test_route_rejects_missing_bearer(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    client = TestClient(app)
    res = client.post(
        "/transcode/voice",
        content=b"OggS" + b"\x00" * 8,
        headers={"content-type": "audio/ogg"},
    )
    assert res.status_code == 401


@pytest.mark.skipif(not (HAS_FFMPEG and HAS_FFPROBE), reason="ffmpeg or ffprobe not installed")
def test_route_ogg_passthrough_with_bearer(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    client = TestClient(app)
    raw = ffmpeg_bytes("ogg", "libopus")
    res = client.post(
        "/transcode/voice",
        content=raw,
        headers={
            "content-type": "audio/ogg",
            "authorization": "Bearer secret",
        },
    )
    assert res.status_code == 200
    assert res.content == raw
    assert res.headers["content-type"].startswith("audio/ogg")


def test_route_garbage_fails_closed(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    client = TestClient(app)
    res = client.post(
        "/transcode/voice",
        content=b"not-an-audio-file",
        headers={
            "content-type": "audio/mp4",
            "authorization": "Bearer secret",
        },
    )
    assert res.status_code == 422
    body = res.json()
    assert body["detail"]["code"] == "AZ4_VOICE_TRANSCODE_FAILED"


def test_health_completes_while_transcode_runs(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")

    def slow(_raw, _mime=None):
        time.sleep(0.4)
        return b"OggS" + b"\x00" * 8

    monkeypatch.setattr("agent.voice_transcode.transcode_voice", slow)

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            transcode = asyncio.create_task(
                client.post(
                    "/transcode/voice",
                    content=b"not-ogg",
                    headers={
                        "content-type": "audio/mp4",
                        "authorization": "Bearer secret",
                    },
                )
            )
            await asyncio.sleep(0.05)
            started = time.perf_counter()
            health = await client.get("/health")
            elapsed_ms = (time.perf_counter() - started) * 1000
            assert health.status_code == 200
            assert elapsed_ms < 200, elapsed_ms
            transcoded = await transcode
            assert transcoded.status_code == 200

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["audio/ogg", "multipart/form-data; boundary=audio"])
async def test_route_rejects_large_content_length_before_reading(monkeypatch, content_type):
    monkeypatch.setenv("AGENT_SECRET", "secret")

    async def unread_body():
        pytest.fail("upload read before rejecting Content-Length")
        yield b""

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/transcode/voice",
            content=unread_body(),
            headers={**AUTH, "content-type": content_type, "content-length": str(MAX_INPUT_BYTES + 1)},
        )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "AZ4_VOICE_TRANSCODE_FAILED"


@pytest.mark.asyncio
@pytest.mark.parametrize("multipart", [False, True])
async def test_route_caps_chunked_upload_during_read(monkeypatch, multipart):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    monkeypatch.setattr("agent.voice_transcode.MAX_INPUT_BYTES", 512)
    headers = {**AUTH, "content-type": "multipart/form-data; boundary=audio" if multipart else "audio/ogg"}

    async def too_big():
        if multipart:
            yield (b'--audio\r\nContent-Disposition: form-data; name="file"; filename="voice.ogg"\r\n'
                   b"Content-Type: audio/ogg\r\n\r\n")
        yield b"x" * 256
        yield b"x" * 300
        pytest.fail("continued to read after exceeding the byte limit")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/transcode/voice", content=too_big(), headers=headers)
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "AZ4_VOICE_TRANSCODE_FAILED"


def test_route_reads_valid_multipart_upload(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")

    def transcode(raw, mime):
        assert raw == b"voice"
        assert mime == "audio/webm"
        return b"encoded"

    monkeypatch.setattr("agent.voice_transcode.transcode_voice", transcode)
    response = TestClient(app).post(
        "/transcode/voice", files={"file": ("voice.webm", b"voice", "audio/webm")}, headers=AUTH,
    )
    assert response.status_code == 200
    assert response.content == b"encoded"


@pytest.mark.asyncio
async def test_route_returns_503_if_two_transcodes_are_busy(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    monkeypatch.setattr("main.VOICE_SLOT_WAIT_SECONDS", 0.05)
    release = threading.Event()
    started = {data: asyncio.Event() for data in (b"first", b"second")}
    loop = asyncio.get_running_loop()

    def transcode(raw, _mime):
        if raw in started:
            loop.call_soon_threadsafe(started[raw].set)
            assert release.wait(3)
        return b"encoded"

    monkeypatch.setattr("agent.voice_transcode.transcode_voice", transcode)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            first = asyncio.create_task(client.post("/transcode/voice", content=b"first", headers=AUTH))
            second = asyncio.create_task(client.post("/transcode/voice", content=b"second", headers=AUTH))
            try:
                await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started.values())), timeout=2)
                crowded = await client.post("/transcode/voice", content=b"third", headers=AUTH)
                assert crowded.status_code == 503
                assert crowded.json()["detail"]["code"] == "AZ4_VOICE_TRANSCODE_FAILED"
            finally:
                release.set()
                first_response, second_response = await asyncio.gather(first, second)
            assert first_response.status_code == second_response.status_code == 200
            recovered = await client.post("/transcode/voice", content=b"third", headers=AUTH)
            assert recovered.status_code == 200
