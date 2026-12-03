import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from agent.rag import RAGEngine, close_embedding_client
from agent.usage import UsageCallback, record_usage


class Supabase:
    def __init__(self, results=None, fail_log=False):
        self.calls = []
        self.rows = []
        self.results = results or {}
        self.fail_log = fail_log

    def rpc(self, name, params):
        self.calls.append((name, params))
        return SimpleNamespace(execute=lambda: SimpleNamespace(data=self.results.get(name, [])))

    def table(self, name):
        assert name == "ai_usage_logs"
        def insert(row):
            self.rows.append(row)
            def execute():
                if self.fail_log:
                    raise RuntimeError("unavailable")
            return SimpleNamespace(execute=execute)
        return SimpleNamespace(insert=insert)


@asynccontextmanager
async def mock_http(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with patch("agent.rag.httpx.AsyncClient", return_value=client) as create:
        try:
            yield client, create
        finally:
            await close_embedding_client()
            await client.aclose()


@pytest.mark.asyncio
async def test_embedding_http_and_scoped_rpcs():
    db = Supabase({"match_knowledge_base": [{"id": "1", "title": "t", "content": "c"}]})
    def handle(request):
        assert request.url == "https://api.openai.com/v1/embeddings"
        assert request.headers["authorization"] == "Bearer openai-key"
        assert json.loads(request.content) == {"model": "text-embedding-3-large", "dimensions": 1536, "input": "hello"}
        return httpx.Response(200, json={"data": [{"embedding": [0.1] * 1536}], "usage": {"prompt_tokens": 7}})
    async with mock_http(handle):
        result = await RAGEngine(db, "openai-key").search("workspace-a", "hello", "agent-a")
    assert "c" in result
    calls = dict(db.calls)
    vector, text = calls["match_knowledge_base"], calls["fulltext_knowledge_base"]
    assert vector["p_workspace_id"] == text["p_workspace_id"] == "workspace-a"
    assert vector["p_agent_id"] == text["p_agent_id"] == "agent-a"
    assert len(json.loads(vector["query_embedding"])) == 1536
    assert db.rows[0]["workspace_id"] == "workspace-a"
    assert db.rows[0]["prompt_tokens"] == 7


@pytest.mark.asyncio
async def test_embedding_client_is_reused_and_closed_by_lifespan(monkeypatch):
    import main

    monkeypatch.setenv("AGENT_SECRET", "test")
    calls = []

    def handle(request):
        calls.append(request.headers["authorization"])
        return httpx.Response(200, json={"data": [{"embedding": [0.1]}]})

    async with mock_http(handle) as (client, create):
        async with main.app.router.lifespan_context(main.app):
            for key in ("first-key", "second-key"):
                await RAGEngine(Supabase(), key).search("w", "q")
            assert create.call_count == 1
            assert not client.is_closed
        assert client.is_closed
    assert calls == ["Bearer first-key", "Bearer second-key"]


@pytest.mark.asyncio
async def test_vector_and_fulltext_rpcs_execute_concurrently():
    both_started = threading.Barrier(2, timeout=2)

    class ConcurrentSupabase:
        def rpc(self, name, _params):
            def execute():
                both_started.wait()
                return SimpleNamespace(data=[{"id": name, "title": name, "content": "resultado"}])

            return SimpleNamespace(execute=execute)

    rag = RAGEngine(ConcurrentSupabase(), "openai-key")
    rag._generate_embedding = AsyncMock(return_value=[0.1])
    context = await rag.search("w", "q")
    assert "match_knowledge_base" in context
    assert "fulltext_knowledge_base" in context


@pytest.mark.asyncio
@pytest.mark.parametrize("candidates", [0, 1, 2, 3, 4])
async def test_rerank_uses_gemini_only_above_three_candidates(candidates):
    rows = [{"id": str(i), "title": str(i), "content": "resultado"} for i in range(candidates)]
    rag = RAGEngine(Supabase({"fulltext_knowledge_base": rows}), None)
    llm = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="[4, 3, 2, 1]")))
    await rag.search("w", "q", llm=llm)
    assert llm.ainvoke.await_count == (1 if candidates > 3 else 0)


@pytest.mark.asyncio
async def test_rerank_timeout_falls_back_to_keyword_order(monkeypatch):
    import agent.rag as rag_module

    monkeypatch.setattr(rag_module, "RERANK_TIMEOUT_SECONDS", 0.02)
    rows = [{"id": str(i), "title": str(i), "content": "especial" if i == 3 else "comum"} for i in range(4)]
    rag = RAGEngine(Supabase({"fulltext_knowledge_base": rows}), None)
    cancelled = asyncio.Event()

    async def stall(_messages):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    llm = SimpleNamespace(ainvoke=stall)
    context = await asyncio.wait_for(rag.search("w", "especial", llm=llm), 1)
    assert cancelled.is_set()
    assert context.splitlines()[1] == "**3**: especial"


def test_context_budget_keeps_ranked_entries_whole_before_truncating():
    from agent.rag import CONTEXT_BUDGET

    first = "primeiro " * 100
    second = "segundo " * 100
    rag = RAGEngine(Supabase(), None)
    context = rag._format_results([
        {"category": "a", "title": "1", "content": first},
        {"category": "b", "title": "2", "content": second},
        {"category": "a", "title": "3", "content": "palavra " * 1000},
        {"category": "c", "title": "4", "content": "fora do orçamento"},
    ])
    assert CONTEXT_BUDGET - len("palavra ") < len(context) <= CONTEXT_BUDGET
    assert context.startswith(f"### A\n**1**: {first}\n### B\n**2**: {second}\n### A\n**3**: ")
    assert context.endswith("palavra…")
    assert "fora do orçamento" not in context


@pytest.mark.asyncio
@pytest.mark.parametrize("key,status", [(None, None), ("wrong", 401)])
async def test_missing_or_wrong_openai_key_keeps_fulltext(key, status):
    db = Supabase({"fulltext_knowledge_base": [{"id": "1", "title": "t", "content": "found"}]})
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(status or 500)
    async with mock_http(handle):
        result = await RAGEngine(db, key).search("w", "q", "a")
    assert "found" in result
    assert len(calls) == (1 if key else 0)
    assert [x[0] for x in db.calls] == ["fulltext_knowledge_base"]
    assert db.calls[0][1]["p_workspace_id"] == "w"
    assert db.calls[0][1]["p_agent_id"] == "a"


@pytest.mark.asyncio
async def test_telemetry_failure_is_non_blocking_and_usage_is_scoped():
    db = Supabase(fail_log=True)
    callback = UsageCallback(db, "workspace-a")
    response = LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok", usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}, response_metadata={"model_name": "gemini-2.5-flash-lite"}))]])
    await callback.on_llm_end(response)
    await record_usage(db, "workspace-b", "openai", "text-embedding-3-large", 10, 0)
    assert [r["workspace_id"] for r in db.rows] == ["workspace-a", "workspace-b"]
    assert db.rows[0]["completion_tokens"] == 3


def test_google_model_and_credentials(monkeypatch):
    from agent.graph import AutozapAgent
    monkeypatch.setenv("SUPABASE_URL", "https://example.test")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "service")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with patch("agent.graph.get_supabase"), patch("agent.graph.DeadlineGemini") as google:
        agent = AutozapAgent("google-key", "gemini-2.5-flash")
        assert agent.rag_engine.openai_api_key is None
        assert google.call_args_list[0].kwargs["google_api_key"] == "google-key"
        with pytest.raises(ValueError, match="Gemini"):
            AutozapAgent("google-key", "gpt-4o")
        assert google.call_count == 2


@pytest.mark.asyncio
async def test_google_timeouts_reach_rpc_and_langchain_does_not_retry():
    from google.api_core.exceptions import ServiceUnavailable
    from langchain_google_genai import ChatGoogleGenerativeAI

    from agent.graph import AutozapAgent

    agent = AutozapAgent("google-key", supabase=Supabase())
    for llm, timeout in ((agent.llm, 8.0), (agent.llm_lite, 4.0)):
        assert llm.timeout == timeout
        assert llm.max_retries == 1
        rpc = AsyncMock(side_effect=ServiceUnavailable("unavailable"))
        with patch.object(ChatGoogleGenerativeAI, "async_client", new_callable=PropertyMock) as client:
            client.return_value = SimpleNamespace(generate_content=rpc)
            with pytest.raises(ServiceUnavailable):
                await llm.ainvoke("Olá")
        rpc.assert_awaited_once()
        assert rpc.call_args.kwargs["timeout"] == timeout


@pytest.mark.asyncio
async def test_generation_deadline_includes_google_client_backoff():
    from langchain_google_genai import ChatGoogleGenerativeAI

    from agent.graph import AutozapAgent, ModelDeadlineExceeded

    llm = AutozapAgent("google-key", supabase=Supabase()).llm
    llm.timeout = 0.02
    cancelled = asyncio.Event()

    async def rpc(**_kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    with patch.object(ChatGoogleGenerativeAI, "async_client", new_callable=PropertyMock) as client:
        client.return_value = SimpleNamespace(generate_content=rpc)
        with pytest.raises(ModelDeadlineExceeded):
            await asyncio.wait_for(llm.ainvoke("Olá"), 1)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_tool_calling_executor_uses_the_per_generation_deadline(monkeypatch):
    from langchain_core.tools import StructuredTool
    from langchain_google_genai import ChatGoogleGenerativeAI

    import agent.graph as graph
    from fake_supabase import FakeSupabase

    agent = graph.AutozapAgent("google-key", supabase=FakeSupabase())
    agent.llm.timeout = 0.02
    agent._fallback_response = AsyncMock(return_value="Resposta direta")
    cancelled = asyncio.Event()

    async def slow_generation(**_kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    def check_availability(date: str) -> str:
        """Consulta disponibilidade."""
        return f"Disponível em {date}"

    tool = StructuredTool.from_function(check_availability)
    monkeypatch.setattr(graph, "create_tools", lambda *_args, **_kwargs: [tool])
    rpc = AsyncMock(side_effect=slow_generation)
    stream = AsyncMock(side_effect=AssertionError("O executor não deve abrir stream"))

    with patch.object(ChatGoogleGenerativeAI, "async_client", new_callable=PropertyMock) as client:
        client.return_value = SimpleNamespace(generate_content=rpc, stream_generate_content=stream)
        result = await asyncio.wait_for(
            agent.process("lead", "workspace", "Olá", {}, edge_knowledge_context="KB"),
            1,
        )

    assert result["response"] == "Resposta direta"
    assert cancelled.is_set()
    rpc.assert_awaited_once()
    assert rpc.call_args.kwargs["timeout"] == 0.02
    assert rpc.call_args.kwargs["request"].tools
    stream.assert_not_called()
    agent._fallback_response.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("edge_context", ["  Base de conhecimento\n\n### Catálogo externo\nSKU 42\n ", "", None])
async def test_context_source_and_direct_fallback_without_openai(edge_context):
    from agent.graph import AutozapAgent
    agent = AutozapAgent.__new__(AutozapAgent)
    agent.supabase = MagicMock()
    agent.llm = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="resposta")))
    agent.llm_lite = MagicMock()
    agent.rag_engine = SimpleNamespace(search=AsyncMock(return_value="Python KB"))
    agent.memory_manager = MagicMock()
    agent.memory_manager.load = AsyncMock(return_value={"history": []})
    agent.memory_manager.sync_missed_messages = AsyncMock(side_effect=lambda _lead, _workspace, memory, _message: memory)
    agent.memory_manager.save = AsyncMock(return_value=False)
    agent.memory_manager.get_chat_messages.return_value = []
    with patch("agent.graph.create_tools", return_value=[]), \
         patch("agent.graph.create_tool_calling_agent") as build_agent, \
         patch("agent.graph.AgentExecutor") as executor, \
         patch("agent.graph.build_system_prompt", return_value="prompt with {literal braces}") as prompt:
        executor.return_value.ainvoke = AsyncMock(side_effect=RuntimeError("agent failed"))
        result = await agent.process("lead", "workspace", "oi", {"id": "agent"}, edge_knowledge_context=edge_context)
    assert result["response"] == "resposta"
    assert prompt.call_args.kwargs["knowledge_context"] == (edge_context or "Python KB")
    if edge_context:
        agent.rag_engine.search.assert_not_called()
    else:
        agent.rag_engine.search.assert_awaited_once()
    assert build_agent.call_args.args[2].messages[0].content == "prompt with {literal braces}"
    assert executor.call_args.kwargs["verbose"] is False
    agent.supabase.table.assert_not_called()
    assert agent.llm.ainvoke.await_count == 1
    assert agent.memory_manager.save.await_count == 1


@pytest.mark.asyncio
async def test_internal_llm_callback_is_propagated_through_langchain():
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    db = Supabase()
    response = AIMessage(content='[1, 2]', usage_metadata={"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}, response_metadata={"model_name": "gemini-2.5-flash-lite"})
    llm = FakeMessagesListChatModel(responses=[response]).with_config({"callbacks": [UsageCallback(db, "w")]})
    rows = [{"id": "1", "title": "a", "content": "a"}, {"id": "2", "title": "b", "content": "b"}]
    assert len(await RAGEngine(db, None)._llm_rerank(rows, "q", llm)) == 2
    assert db.rows[0]["workspace_id"] == "w"
    assert db.rows[0]["model"] == "gemini-2.5-flash-lite"


@pytest.mark.asyncio
async def test_rpc_failure_yields_empty_context():
    db = Supabase()
    db.rpc = MagicMock(side_effect=RuntimeError("RPC unavailable"))
    assert await RAGEngine(db, None).search("workspace", "q", "agent") == ""

@pytest.mark.asyncio
@pytest.mark.parametrize('key', ['AIzaSy-audit-fake', '  AIzaSy-audit-fake  ', '   '])
async def test_google_or_blank_key_never_reaches_openai(key):
    db = Supabase({'fulltext_knowledge_base': [{'id': '1', 'title': 't', 'content': 'found'}]})
    calls = []
    async with mock_http(lambda request: calls.append(request) or httpx.Response(401)):
        assert 'found' in await RAGEngine(db, key).search('w', 'q')
    assert not calls


@pytest.mark.asyncio
async def test_unknown_and_versioned_models_are_not_free():
    db = Supabase()
    await record_usage(db, 'w', 'gemini', 'gemini-unknown', 1, 1)
    await record_usage(db, 'w', 'gemini', 'models/gemini-2.5-flash-001', 1, 1)
    await record_usage(db, 'w', 'gemini', 'google/gemini-2.5-flash', 1, 1)
    assert all(row['estimated_cost_usd'] is None for row in db.rows[:2])
    assert db.rows[2]['estimated_cost_usd'] > 0


def test_google_rejects_openai_key_and_normalizes_models(monkeypatch):
    from agent.graph import AutozapAgent
    monkeypatch.setenv('SUPABASE_URL', 'https://example.test')
    monkeypatch.setenv('SUPABASE_SERVICE_ROLE_KEY', 'service')
    with patch('agent.graph.get_supabase'), patch('agent.graph.DeadlineGemini') as google:
        with pytest.raises(ValueError):
            AutozapAgent(' sk-fake ', 'gemini-2.5-flash')
        assert not google.called
        for model in ('models/gemini-2.5-flash', 'google/gemini-2.5-flash'):
            AutozapAgent(' google-key ', model)
            assert google.call_args_list[-2].kwargs['model'] == 'gemini-2.5-flash'
            assert google.call_args_list[-2].kwargs['google_api_key'] == 'google-key'

@pytest.mark.asyncio
async def test_stalled_logger_has_deadline_and_bounded_workers(monkeypatch, caplog):
    import asyncio
    import threading
    import time
    import agent.usage as usage

    release = threading.Event()
    started = []
    lock = threading.Lock()
    class StalledDB:
        def table(self, _name):
            def insert(row):
                def execute():
                    with lock:
                        started.append(row['workspace_id'])
                    release.wait(5)
                    raise RuntimeError('secret-payload')
                return SimpleNamespace(execute=execute)
            return SimpleNamespace(insert=insert)
    monkeypatch.setattr(usage, '_USAGE_DEADLINE', 0.05, raising=False)
    try:
        begin = time.monotonic()
        heartbeat = asyncio.Event()
        async def tick():
            await asyncio.sleep(0.01)
            heartbeat.set()
        await asyncio.gather(tick(), *(record_usage(StalledDB(), f'w{i}', 'gemini', 'unknown', 1, 1) for i in range(12)))
        assert heartbeat.is_set()
        assert time.monotonic() - begin < 0.5
        assert len(started) == 4
        assert len(set(started)) == 4
        assert 'secret-payload' not in caplog.text
    finally:
        release.set()
        for _ in range(100):
            if not any(t.name == 'ai-usage' and t.is_alive() for t in threading.enumerate()):
                break
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_principal_and_fallback_callbacks_record_once_per_call():
    from agent.graph import AutozapAgent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    db = Supabase()
    def response():
        return AIMessage(content='ok', usage_metadata={'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}, response_metadata={'model_name': 'gemini-2.5-flash'})
    agent = AutozapAgent.__new__(AutozapAgent)
    agent.llm = FakeMessagesListChatModel(responses=[response(), response()])
    callback_a, callback_b = UsageCallback(db, 'a'), UsageCallback(db, 'b')
    await agent.llm.ainvoke('principal', config={'callbacks': [callback_a]})
    assert await agent._fallback_response('system', [], 'fallback', callback_b) == 'ok'
    assert [r['workspace_id'] for r in db.rows] == ['a', 'b']
