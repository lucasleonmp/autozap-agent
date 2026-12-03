import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import agent.graph as graph
from agent.memory import MemoryManager, drain_compression_tasks
from fake_supabase import FakeSupabase, Query


WORKSPACE = "workspace"
LEAD = "lead"
START = "2026-01-01T00:00:00+00:00"


def user(content):
    return {"role": "user", "content": content}


def reply(content):
    return {"role": "assistant", "content": content}


def memory_db(history):
    return FakeSupabase({
        "chat_memory": [{
            "id": "memory", "lead_id": LEAD, "workspace_id": WORKSPACE,
            "conversation_history": history, "last_interaction": START,
            "updated_at": START, "conversation_summary": None, "lead_profile": {},
        }],
    })


def row(content, direction, row_id, timestamp="2026-01-01T01:00:00+00:00"):
    return {
        "id": f"{row_id:03}", "workspace_id": WORKSPACE, "lead_id": LEAD,
        "content": content, "direction": direction, "created_at": timestamp,
    }


@pytest.mark.asyncio
async def test_sync_skips_current_inbound_and_previous_reply_but_keeps_repeated_text():
    history = [user("Antes"), {**reply("Minha resposta"), "source": "agent"}]
    db = memory_db(history)
    db.tables["messages"] = [
        row("sim", "inbound", 1),
        row("Minha resposta", "outbound", 2),
        row("Minha resposta", "outbound_manual", 3),
        row("Como posso ajudar?", "outbound_manual", 4),
        row("sim", "inbound", 5),
    ]
    manager = MemoryManager(db)
    memory = await manager.load(LEAD, WORKSPACE)
    synced = await manager.sync_missed_messages(LEAD, WORKSPACE, memory, "sim")
    assert synced["history"] == [*history, user("sim"), reply("Minha resposta"), reply("Como posso ajudar?")]
    await manager.save(LEAD, WORKSPACE, [user("sim"), reply("Certo")], synced)
    assert db.tables["chat_memory"][0]["conversation_history"] == [
        *history, user("sim"), reply("Minha resposta"), reply("Como posso ajudar?"), user("sim"), reply("Certo"),
    ]


@pytest.mark.asyncio
async def test_sync_pages_by_timestamp_and_id_and_keeps_latest_50():
    db = memory_db([])
    db.tables["messages"] = [row(f"Mensagem {i}", "inbound", i) for i in range(72)]
    db.tables["messages"].append(row("atual", "inbound", 72))
    manager = MemoryManager(db)
    memory = await manager.load(LEAD, WORKSPACE)
    synced = await manager.sync_missed_messages(LEAD, WORKSPACE, memory, "atual")
    assert synced["history"] == [user(f"Mensagem {i}") for i in range(22, 72)]
    assert len([table for table, _ in db.queries if table == "messages"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("responses", [
    [RuntimeError("compression unavailable")],
    [SimpleNamespace(content="Resumo"), RuntimeError("facts unavailable")],
    [SimpleNamespace(content="Resumo"), SimpleNamespace(content='["not", "an", "object"]')],
])
async def test_bad_summarization_still_saves_uncompressed_turn(responses, caplog):
    history = [user(f"Mensagem {i}") for i in range(20)]
    db = memory_db(history)
    manager = MemoryManager(db)
    memory = await manager.load(LEAD, WORKSPACE)
    turn = [user("Nova mensagem"), reply("Nova resposta")]
    llm = SimpleNamespace(ainvoke=AsyncMock(side_effect=responses))
    assert await manager.save(LEAD, WORKSPACE, turn, memory)
    manager.schedule_compression(LEAD, WORKSPACE, llm)
    llm.ainvoke.assert_not_awaited()
    await drain_compression_tasks()
    stored = db.tables["chat_memory"][0]
    assert stored["conversation_history"] == [*history, *turn]
    assert stored["conversation_summary"] is None
    assert stored["lead_profile"] == {}
    assert "Falha ao comprimir memória" in caplog.text


@pytest.mark.asyncio
async def test_write_during_compression_does_not_get_overwritten():
    history = [user(f"Mensagem {i}") for i in range(20)]
    db = memory_db(history)
    manager = MemoryManager(db)
    memory = await manager.load(LEAD, WORKSPACE)
    extra = [user("Outro canal"), reply("Atendimento humano")]
    turn = [user("Nova mensagem"), reply("Nova resposta")]

    summarizing = asyncio.Event()
    resume = asyncio.Event()

    async def summarize(messages, _previous_summary, _llm):
        assert messages == history[:10]
        summarizing.set()
        await resume.wait()
        return "Resumo antigo"

    manager._compress_history = AsyncMock(side_effect=summarize)
    manager._extract_lead_facts = AsyncMock(return_value={"nome": "Ana"})
    assert await manager.save(LEAD, WORKSPACE, turn, memory)
    manager.schedule_compression(LEAD, WORKSPACE, MagicMock())
    try:
        await asyncio.wait_for(summarizing.wait(), 1)

        async def append_turn():
            async with MemoryManager.turn_lock(WORKSPACE, LEAD):
                latest = await manager.load(LEAD, WORKSPACE)
                await manager.save(LEAD, WORKSPACE, extra, latest)

        await asyncio.wait_for(append_turn(), 1)
        manager.schedule_compression(LEAD, WORKSPACE, MagicMock())
    finally:
        resume.set()
        await drain_compression_tasks()

    stored = db.tables["chat_memory"][0]
    assert stored["conversation_history"] == [*history[10:], *turn, *extra]
    assert stored["conversation_summary"] == "Resumo antigo"
    assert stored["lead_profile"] == {"nome": "Ana"}
    manager._compress_history.assert_awaited_once()


@pytest.mark.asyncio
async def test_version_filter_preserves_external_write_between_refresh_and_update(monkeypatch):
    history = [user(f"Mensagem {i}") for i in range(22)]
    db = memory_db(history)
    manager = MemoryManager(db)
    extra = user("Outro canal")
    execute = Query.execute

    def race(query):
        if query.changes and "conversation_summary" in query.changes:
            db.tables["chat_memory"][0].update(
                conversation_history=[*history, extra], updated_at="2026-01-01T02:00:00+00:00",
            )
        return execute(query)

    monkeypatch.setattr(Query, "execute", race)
    llm = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
        SimpleNamespace(content="Resumo"), SimpleNamespace(content="{}"),
    ]))
    manager.schedule_compression(LEAD, WORKSPACE, llm)
    await drain_compression_tasks()

    stored = db.tables["chat_memory"][0]
    assert stored["conversation_history"] == [*history, extra]
    assert stored["conversation_summary"] is None
    assert db.writes == []


@pytest.mark.asyncio
async def test_shutdown_cancels_pending_compression_after_grace_period():
    history = [user(f"Mensagem {i}") for i in range(22)]
    db = memory_db(history)
    manager = MemoryManager(db)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def summarize(*_args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    llm = SimpleNamespace(ainvoke=summarize)
    manager.schedule_compression(LEAD, WORKSPACE, llm)
    await asyncio.wait_for(started.wait(), 1)
    await drain_compression_tasks(grace_seconds=0)
    assert cancelled.is_set()
    assert db.writes == []


@pytest.mark.asyncio
async def test_two_agent_instances_serialize_turns_and_preserve_latest_history(monkeypatch):
    initial = [user("Primeira mensagem")]
    db = memory_db(initial)
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()
    contexts = {}

    def agent_instance():
        agent = graph.AutozapAgent.__new__(graph.AutozapAgent)
        agent.supabase = db
        agent.llm = MagicMock()
        agent.llm_lite = MagicMock()
        agent.rag_engine = SimpleNamespace(search=AsyncMock(return_value=""))
        agent.memory_manager = MemoryManager(db)
        return agent

    async def execute(inputs, config):
        name = inputs["input"]
        contexts[name] = [msg.content for msg in inputs["chat_history"]]
        if name == "Um":
            first_started.set()
            await release_first.wait()
        return {"output": f"Resposta {name}"}

    monkeypatch.setattr(graph, "create_tools", MagicMock(return_value=[]))
    monkeypatch.setattr(graph, "create_tool_calling_agent", MagicMock())
    monkeypatch.setattr(graph, "AgentExecutor", lambda **_kwargs: SimpleNamespace(ainvoke=execute))
    first = asyncio.create_task(agent_instance().process(LEAD, WORKSPACE, "Um", {}))
    await asyncio.wait_for(first_started.wait(), 1)

    async def second_turn():
        second_started.set()
        return await agent_instance().process(LEAD, WORKSPACE, "Dois", {})

    second = asyncio.create_task(second_turn())
    try:
        await asyncio.wait_for(second_started.wait(), 1)
        assert "Dois" not in contexts
        assert len([table for table, _ in db.queries if table == "chat_memory"]) == 1
        db.tables["chat_memory"][0]["conversation_history"] = [*initial, reply("Resposta externa")]
    finally:
        release_first.set()

    await asyncio.gather(first, second)
    assert contexts["Dois"] == ["Primeira mensagem", "Resposta externa", "Um", "Resposta Um"]
    assert db.tables["chat_memory"][0]["conversation_history"] == [
        *initial, reply("Resposta externa"), user("Um"), reply("Resposta Um"), user("Dois"), reply("Resposta Dois"),
    ]
