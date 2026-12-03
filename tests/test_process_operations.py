import asyncio
import hashlib
import json
import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from langchain_core.tools import StructuredTool

import agent.graph as graph
import main
from agent.memory import MemoryManager, drain_compression_tasks
from fake_supabase import FakeSupabase, Query


PAYLOAD = {"lead_id": "lead", "workspace_id": "workspace", "chat_id": "chat", "message": "sim"}
HEADERS = {"authorization": "Bearer secret"}


@pytest.fixture
def process_agent(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    monkeypatch.setattr(main, "_find_lead", lambda *_args: {"name": "Lead"})
    monkeypatch.setattr(main, "_running_processes", {})
    monkeypatch.setattr(main, "_process_results", OrderedDict())
    agent = SimpleNamespace(process=AsyncMock(return_value={"response": "Oi", "status": "success"}))
    monkeypatch.setattr(main, "get_agent", lambda *_args: agent)
    return agent


def api_client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url="http://test",
        headers=HEADERS,
    )


def use_real_agent(process_agent, monkeypatch, db, llm_lite=None):
    agent = graph.AutozapAgent.__new__(graph.AutozapAgent)
    agent.supabase = db
    agent.llm = MagicMock()
    agent.llm_lite = SimpleNamespace(with_config=lambda _config: llm_lite)
    agent.rag_engine = SimpleNamespace(search=AsyncMock(return_value=""))
    agent.memory_manager = MemoryManager(db)
    process_agent.process = agent.process

    monkeypatch.setattr(graph, "create_tools", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(graph, "create_tool_calling_agent", MagicMock())
    monkeypatch.setattr(graph, "AgentExecutor", lambda **_kwargs: SimpleNamespace(
        ainvoke=AsyncMock(return_value={"output": "Resposta salva"}),
    ))


@pytest.mark.asyncio
async def test_health_can_respond_while_memory_query_is_blocked(process_agent, monkeypatch):
    db = FakeSupabase()
    use_real_agent(process_agent, monkeypatch, db)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    execute = Query.execute

    def slow_execute(query):
        if query.table == "chat_memory" and not started.is_set():
            loop.call_soon_threadsafe(started.set)
            release.wait(3)
            finished.set()
        return execute(query)

    monkeypatch.setattr(Query, "execute", slow_execute)
    async with api_client() as client:
        pending = asyncio.create_task(client.post("/process", json=PAYLOAD))
        try:
            await asyncio.wait_for(started.wait(), 1)
            assert (await client.get("/health")).json()["status"] == "ok"
            assert not finished.is_set()
        finally:
            release.set()
            result = await pending
        assert result.status_code == 200


@pytest.mark.asyncio
async def test_process_persists_and_returns_response_before_compression_finishes(
    process_agent, monkeypatch, caplog,
):
    history = [{"role": "user", "content": f"Mensagem {i}"} for i in range(20)]
    db = FakeSupabase({"chat_memory": [{
        "id": "memory", "lead_id": PAYLOAD["lead_id"], "workspace_id": PAYLOAD["workspace_id"],
        "conversation_history": history, "updated_at": "2026-01-01T00:00:00+00:00",
    }]})
    started = asyncio.Event()
    release = asyncio.Event()

    async def summarize(_messages):
        started.set()
        await release.wait()
        raise RuntimeError("conteúdo privado")

    llm_lite = SimpleNamespace(ainvoke=summarize)
    use_real_agent(process_agent, monkeypatch, db, llm_lite)
    try:
        async with api_client() as client:
            result = await asyncio.wait_for(client.post("/process", json=PAYLOAD), 1)
        assert result.status_code == 200
        assert result.json()["response"] == "Resposta salva"
        expected = [
            *history, {"role": "user", "content": PAYLOAD["message"]},
            {"role": "assistant", "content": "Resposta salva"},
        ]
        assert db.tables["chat_memory"][0]["conversation_history"] == expected
        await asyncio.wait_for(started.wait(), 1)
    finally:
        release.set()
        await drain_compression_tasks()

    assert db.tables["chat_memory"][0]["conversation_history"] == expected
    assert "Falha ao comprimir memória (RuntimeError)" in caplog.text
    assert "conteúdo privado" not in caplog.text


def test_agent_cache_uses_hashed_keys_and_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(main, "_agents", OrderedDict())
    monkeypatch.setattr(main, "get_supabase", lambda: None)
    factory = MagicMock(side_effect=lambda **_kwargs: object())
    monkeypatch.setattr(main, "_get_agent_class", lambda: factory)

    model = "gemini-2.5-flash"
    oldest = main.get_agent("old-key", model)
    second = main.get_agent("second-key", model)
    for index in range(main.AGENT_CACHE_LIMIT - 2):
        main.get_agent(f"key-{index}", model)
    assert main.get_agent("old-key", model) is oldest
    different_model = "gemini-2.5-flash-lite"
    assert main.get_agent("old-key", different_model) is not oldest
    assert len(main._agents) == main.AGENT_CACHE_LIMIT
    assert main.get_agent("old-key", model) is oldest
    assert main.get_agent("second-key", model) is not second
    expected_key = hashlib.sha256(json.dumps(("old-key", model)).encode()).hexdigest()
    assert main._agents[expected_key] is oldest
    assert all(len(bytes.fromhex(key)) == 32 for key in main._agents)


def test_postgrest_client_applies_http_timeouts(monkeypatch):
    from agent.database import get_supabase

    monkeypatch.setenv("SUPABASE_URL", "https://example.test")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "fake-key")
    get_supabase.cache_clear()
    try:
        client = get_supabase().postgrest
        assert client.session.timeout.connect == client.session.timeout.pool == 2.0
        assert client.session.timeout.read == 5.0
        assert client.session.timeout.write == 1.5
        assert not getattr(client, "retry_enabled", False)
    finally:
        get_supabase.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation_id", [None, "stable-message-id"])
async def test_concurrent_duplicates_share_execution_but_only_operations_replay(
    process_agent, monkeypatch, operation_id,
):
    started = asyncio.Event()
    release = asyncio.Event()
    duplicate_joined = asyncio.Event()

    class ObservedRegistry(dict):
        def get(self, key, default=None):
            result = super().get(key, default)
            if result is not None and not result[1].done():
                duplicate_joined.set()
            return result

    monkeypatch.setattr(main, "_running_processes", ObservedRegistry())

    async def process(**_kwargs):
        started.set()
        await release.wait()
        return {"response": "agendado", "tools_used": ["schedule_appointment"]}

    process_agent.process.side_effect = process
    payload = {**PAYLOAD, "operation_id": operation_id}
    async with api_client() as client:
        first = asyncio.create_task(client.post("/process", json=payload))
        await asyncio.wait_for(started.wait(), 1)
        second = asyncio.create_task(client.post("/process", json=payload))
        try:
            await asyncio.wait_for(duplicate_joined.wait(), 1)
            assert process_agent.process.await_count == 1
        finally:
            release.set()

        a, b = await asyncio.gather(first, second)
        assert a.status_code == b.status_code == 200
        assert a.json() == b.json()
        assert a.json()["tools_used"] == ["schedule_appointment"]

        repeated = await client.post("/process", json=payload)
        assert repeated.status_code == 200
        assert process_agent.process.await_count == (1 if operation_id else 2)


@pytest.mark.asyncio
async def test_client_cancel_does_not_cancel_the_shared_operation(process_agent):
    started = asyncio.Event()
    release = asyncio.Event()

    async def process(**_kwargs):
        started.set()
        await release.wait()
        return {"response": "recebido"}

    process_agent.process.side_effect = process
    payload = {**PAYLOAD, "operation_id": "detached"}
    async with api_client() as client:
        first = asyncio.create_task(client.post("/process", json=payload))
        await asyncio.wait_for(started.wait(), 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert (await client.post("/process", json=payload)).json()["response"] == "recebido"
        assert process_agent.process.await_count == 1


@pytest.mark.asyncio
async def test_operation_results_are_scoped_and_expire(process_agent, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(main, "time", SimpleNamespace(time=lambda: 0, monotonic=lambda: now[0]))
    payload = {**PAYLOAD, "operation_id": "shared"}
    async with api_client() as client:
        assert (await client.post("/process", json=payload)).status_code == 200
        assert (await client.post("/process", json={**payload, "workspace_id": "another"})).status_code == 200
        assert (await client.post("/process", json={**payload, "lead_id": "another"})).status_code == 409
        now[0] += 599
        assert (await client.post("/process", json=payload)).status_code == 200
        assert process_agent.process.await_count == 2
        now[0] += 1
        assert (await client.post("/process", json=payload)).status_code == 200
        assert process_agent.process.await_count == 3


@pytest.mark.asyncio
async def test_failed_operations_are_not_cached(process_agent):
    process_agent.process.side_effect = [RuntimeError("offline"), {"response": "recovered"}]
    async with api_client() as client:
        payload = {**PAYLOAD, "operation_id": "retry"}
        assert (await client.post("/process", json=payload)).status_code == 500
        assert (await client.post("/process", json=payload)).json()["response"] == "recovered"
        assert process_agent.process.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool_name", "action", "fallback"), [
    ("check_availability", "list", True),
    ("manage_stay_reservation", "list", True),
    ("manage_stay_reservation", "cancel", False),
    ("send_quote", "create", False),
    ("schedule_appointment", "create", False),
    ("request_ride", "create", False),
])
async def test_executor_failure_uses_neutral_reply_after_write_tool(
    tool_name, action, fallback, monkeypatch,
):
    def run(action: str) -> str:
        return f"{action} completed"

    actual_tool = StructuredTool.from_function(run, name=tool_name, description="Test tool.")

    async def execute(_inputs, config):
        assert await actual_tool.ainvoke({"action": action}, config=config) == f"{action} completed"
        raise RuntimeError("executor interrupted")

    agent = graph.AutozapAgent.__new__(graph.AutozapAgent)
    agent.supabase = MagicMock()
    agent.llm = MagicMock()
    agent.llm_lite = MagicMock()
    agent.rag_engine = SimpleNamespace(search=AsyncMock(return_value=""))
    agent._fallback_response = AsyncMock(return_value="Resposta sem ferramentas")
    agent.memory_manager = MagicMock()
    agent.memory_manager.load = AsyncMock(return_value={"history": []})
    agent.memory_manager.sync_missed_messages = AsyncMock(return_value={"history": []})
    agent.memory_manager.save = AsyncMock()
    agent.memory_manager.get_chat_messages.return_value = []
    agent.memory_manager.format_for_prompt.return_value = ""

    monkeypatch.setattr(graph, "create_tools", lambda *args, **kwargs: [actual_tool])
    monkeypatch.setattr(graph, "create_tool_calling_agent", MagicMock())
    monkeypatch.setattr(graph, "AgentExecutor", lambda **_kwargs: SimpleNamespace(ainvoke=execute))

    result = await agent.process("lead", "workspace", "Mensagem", {})
    assert result["tools_used"] == [tool_name]
    if fallback:
        agent._fallback_response.assert_awaited_once()
        assert result["response"] == "Resposta sem ferramentas"
    else:
        agent._fallback_response.assert_not_awaited()
        assert "não consegui verificar o resultado" in result["response"]
    agent.memory_manager.save.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("writes", [False, True])
async def test_turn_deadlines_cancel_executor_and_bound_the_read_only_fallback(writes, monkeypatch):
    db = FakeSupabase()
    agent = graph.AutozapAgent("google-key", supabase=db)
    executor_cancelled = asyncio.Event()
    fallback_cancelled = asyncio.Event()

    async def stall(cancelled):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def execute(_inputs, config):
        if writes:
            tracker = next(cb for cb in config["callbacks"] if isinstance(cb, graph.ToolExecutionTracker))
            tracker.on_tool_start({"name": "schedule_appointment"}, "")
        await stall(executor_cancelled)

    async def fallback(*_args):
        await stall(fallback_cancelled)

    agent._fallback_response = AsyncMock(side_effect=fallback)
    monkeypatch.setattr(graph, "EXECUTOR_DEADLINE_SECONDS", 0.1)
    monkeypatch.setattr(graph, "FALLBACK_DEADLINE_SECONDS", 0.2)
    monkeypatch.setattr(graph, "create_tools", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(graph, "create_tool_calling_agent", MagicMock())
    monkeypatch.setattr(graph, "AgentExecutor", lambda **_kwargs: SimpleNamespace(ainvoke=execute))

    turn = agent.process("lead", "workspace", "Olá", {}, edge_knowledge_context="KB")
    if writes:
        result = await asyncio.wait_for(turn, 1)
        assert result["tools_used"] == ["schedule_appointment"]
        assert "não consegui verificar o resultado" in result["response"]
        agent._fallback_response.assert_not_called()
    else:
        async with asyncio.timeout(1) as test_deadline:
            with pytest.raises(TimeoutError):
                await turn
        assert not test_deadline.expired()
        agent._fallback_response.assert_awaited_once()
        assert fallback_cancelled.is_set()
    assert executor_cancelled.is_set()
