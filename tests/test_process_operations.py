import asyncio
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from langchain_core.tools import StructuredTool

import agent.graph as graph
import main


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
