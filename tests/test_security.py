from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from langsmith import get_tracing_context, tracing_context

import main
from agent.memory import MemoryManager
from agent.prompts import build_system_prompt
from agent.rider_tools import workspace_has_rider
from agent.stay_tools import workspace_has_stay
from agent.tools import create_tools


LEAD_ID = "12345678-1234-1234-1234-123456789abc"
WORKSPACE_ID = "87654321-1234-1234-1234-123456789abc"
OTHER_WORKSPACE = "aaaaaaaa-1234-1234-1234-123456789abc"
PAYLOAD = {"lead_id": LEAD_ID, "workspace_id": WORKSPACE_ID, "message": "Oi"}
AUTH = {"authorization": "Bearer secret"}
CORE_TOOLS = [
    "get_lead_info", "create_update_lead", "transfer_to_human", "search_knowledge_base", "register_note",
]


class FakeSupabase:
    def __init__(self, tables=None, fail_table=None):
        self.tables = tables or {}
        self.fail_table = fail_table
        self.queries = []

    def table(self, name):
        return Query(self, name)


class Query:
    def __init__(self, db, table):
        self.db = db
        self.table = table
        self.filters = {}
        self.sort_column = None
        self.max_rows = None
        self.one = False
        self.changes = None

    def select(self, _columns):
        return self

    def update(self, changes):
        self.changes = changes
        return self

    def eq(self, column, value):
        self.filters[column] = value
        return self

    def order(self, column, desc=False):
        self.sort_column = column
        return self

    def limit(self, count):
        self.max_rows = count
        return self

    def single(self):
        self.one = True
        return self

    def gt(self, _column, _value):
        return self

    def in_(self, _column, _values):
        return self

    def execute(self):
        self.db.queries.append((self.table, self.filters.copy()))
        if self.table == self.db.fail_table:
            raise RuntimeError("private query data")
        rows = [
            row for row in self.db.tables.get(self.table, [])
            if all(row.get(column) == value for column, value in self.filters.items())
        ]
        if self.sort_column:
            rows.sort(key=lambda row: row[self.sort_column])
        if self.changes:
            for row in rows:
                row.update(self.changes)
        rows = rows[:self.max_rows]
        return SimpleNamespace(data=(rows[0] if rows else None) if self.one else rows)


@pytest.mark.parametrize("secret", [None, ""])
def test_protected_routes_fail_closed_and_log_once(monkeypatch, caplog, secret):
    if secret is None:
        monkeypatch.delenv("AGENT_SECRET", raising=False)
    else:
        monkeypatch.setenv("AGENT_SECRET", secret)
    with TestClient(main.app) as client:
        assert client.post("/process", content=b"bad json").status_code == 503
        assert client.post("/transcode/voice", headers=AUTH).status_code == 503
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
    assert caplog.text.count("AGENT_SECRET ausente") == 1


@pytest.mark.parametrize("header", [None, "secret", "Bearer wrong", "Basic secret", "Bearer  secret", "Bearer secret "])
def test_process_rejects_invalid_authorization(monkeypatch, header):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    with TestClient(main.app) as client:
        response = client.post("/process", headers={"authorization": header} if header else {})
    assert response.status_code == 401


def test_process_checks_lead_ownership_before_initializing_agent(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    db = FakeSupabase({"leads": [{"id": LEAD_ID, "name": "Ada", "workspace_id": OTHER_WORKSPACE}]})
    monkeypatch.setattr(main, "get_supabase", lambda: db)
    get_agent = Mock()
    monkeypatch.setattr(main, "get_agent", get_agent)
    response = TestClient(main.app).post("/process", json=PAYLOAD, headers=AUTH)
    assert response.status_code == 404
    assert response.json() == {"detail": "lead_not_found"}
    assert db.queries == [("leads", {"id": LEAD_ID, "workspace_id": WORKSPACE_ID})]
    get_agent.assert_not_called()


def test_process_reuses_owned_lead_and_preserves_tracing_context(monkeypatch):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    db = FakeSupabase({"leads": [{"id": LEAD_ID, "name": "Ada", "workspace_id": WORKSPACE_ID}]})
    monkeypatch.setattr(main, "get_supabase", lambda: db)

    async def process(**kwargs):
        assert kwargs["lead_name"] == "Ada"
        assert get_tracing_context()["enabled"] is True
        return {"response": "Olá"}

    agent = SimpleNamespace(process=AsyncMock(side_effect=process))
    monkeypatch.setattr(main, "get_agent", lambda *_: agent)
    with tracing_context(enabled=True):
        response = TestClient(main.app).post("/process", json=PAYLOAD, headers={"authorization": "bEaReR secret"})
    assert response.status_code == 200
    assert response.json()["response"] == "Olá"
    agent.process.assert_awaited_once()


@pytest.mark.parametrize("failure", ["lookup", "agent"])
def test_process_errors_hide_details_and_log_scoped_traceback(monkeypatch, caplog, failure):
    monkeypatch.setenv("AGENT_SECRET", "secret")
    db = FakeSupabase(
        {"leads": [{"id": LEAD_ID, "name": "Ada", "workspace_id": WORKSPACE_ID}]},
        fail_table="leads" if failure == "lookup" else None,
    )
    agent = SimpleNamespace(process=AsyncMock(side_effect=RuntimeError("private conversation data")))
    monkeypatch.setattr(main, "get_supabase", lambda: db)
    monkeypatch.setattr(main, "get_agent", lambda *_: agent)
    response = TestClient(main.app).post("/process", json=PAYLOAD, headers=AUTH)
    assert response.status_code == 500
    assert response.json() == {"detail": "internal_error"}
    assert "private " not in caplog.text
    assert LEAD_ID[:8] in caplog.text and LEAD_ID not in caplog.text
    assert WORKSPACE_ID[:8] in caplog.text and WORKSPACE_ID not in caplog.text
    assert 'File "' in caplog.text


@pytest.mark.parametrize("enabled", [None, [], ["not_a_tool", "get_lead_info"]])
def test_create_tools_defaults_to_core_without_billing_queries(enabled):
    db = FakeSupabase(fail_table="subscriptions")
    tools = create_tools(db, WORKSPACE_ID, LEAD_ID, enabled_tools=enabled)
    assert [tool.name for tool in tools] == CORE_TOOLS
    assert db.queries == []


def test_create_tools_includes_configured_tools_and_pairs_scheduling():
    tools = create_tools(
        FakeSupabase(), WORKSPACE_ID, LEAD_ID,
        enabled_tools=["schedule_appointment", "not_a_tool", "check_lead_quotes"],
    )
    assert [tool.name for tool in tools] == CORE_TOOLS + [
        "schedule_appointment", "check_lead_quotes", "list_professionals",
    ]


@pytest.mark.parametrize("failure_table", [None, "subscriptions", "workspaces"])
def test_create_tools_denies_verticals_without_entitlement(failure_table):
    db = FakeSupabase(fail_table=failure_table)
    tools = create_tools(db, WORKSPACE_ID, LEAD_ID, enabled_tools=["quote_stay", "request_ride"])
    assert [tool.name for tool in tools] == CORE_TOOLS


@pytest.mark.parametrize("gate,addon", [(workspace_has_stay, "addon_stay"), (workspace_has_rider, "addon_rider")])
def test_vertical_gate_uses_only_primary_workspace_for_same_owner(gate, addon):
    db = FakeSupabase({
        "workspaces": [
            {"id": OTHER_WORKSPACE, "owner_id": "different", "created_at": 1},
            {"id": WORKSPACE_ID, "owner_id": "owner", "created_at": 3},
            {"id": "primary", "owner_id": "owner", "created_at": 2},
        ],
        "subscriptions": [
            {"workspace_id": OTHER_WORKSPACE, "plan_type": "trial", addon: True},
            {"workspace_id": "primary", "plan_type": "paid", addon: True},
        ],
    })
    assert gate(db, WORKSPACE_ID) is True
    assert db.queries[-1] == ("subscriptions", {"workspace_id": "primary"})

    db.tables["subscriptions"].pop()
    assert gate(db, WORKSPACE_ID) is False

    db.tables["subscriptions"].append({"workspace_id": "primary", "plan_type": "trial"})
    assert gate(db, WORKSPACE_ID) is True
    db.tables["subscriptions"].append({"workspace_id": WORKSPACE_ID, "plan_type": "paid", addon: False})
    assert gate(db, WORKSPACE_ID) is False


def test_create_tools_exposes_only_requested_authorized_vertical_tools():
    db = FakeSupabase({"subscriptions": [{"workspace_id": WORKSPACE_ID, "addon_rider": True, "addon_stay": False}]})
    tools = create_tools(db, WORKSPACE_ID, LEAD_ID, enabled_tools=["request_ride", "quote_stay"])
    assert [tool.name for tool in tools] == CORE_TOOLS + ["request_ride"]


@pytest.mark.asyncio
async def test_memory_reads_and_updates_are_workspace_scoped():
    db = FakeSupabase({
        "messages": [
            {
                "lead_id": LEAD_ID, "workspace_id": OTHER_WORKSPACE, "content": "outra conta",
                "direction": "inbound", "created_at": "2026-12-03",
            },
            {
                "lead_id": LEAD_ID, "workspace_id": WORKSPACE_ID, "content": "olá",
                "direction": "inbound", "created_at": "2026-12-03",
            },
        ],
        "chat_memory": [{"id": "memory-id", "workspace_id": OTHER_WORKSPACE, "conversation_history": []}],
    })
    manager = MemoryManager(db)
    current = await manager.sync_missed_messages(LEAD_ID, WORKSPACE_ID, {"last_interaction": "yesterday"})
    assert current["history"] == [{"role": "user", "content": "olá"}]
    await manager.save("memory-id", LEAD_ID, WORKSPACE_ID, current["history"], current)
    assert db.tables["chat_memory"][0]["conversation_history"] == []


def test_tool_errors_do_not_include_or_log_raw_query_data(caplog):
    db = FakeSupabase(fail_table="leads")
    lead_info = create_tools(db, WORKSPACE_ID, LEAD_ID)[0]
    assert lead_info.invoke({}) == "Erro ao buscar info do lead"
    assert "private query data" not in caplog.text
    assert "RuntimeError" in caplog.text
    assert db.queries == [("leads", {"id": LEAD_ID, "workspace_id": WORKSPACE_ID})]


def test_prompt_preserves_literal_customer_text():
    prompt = build_system_prompt(
        {"enabled_tools": CORE_TOOLS},
        memory_context="Preferência: café & pão <quentinho>",
        knowledge_context="Pizza & refri por R$ 30 <promo>",
        lead_name="João & Maria",
    )
    assert "<memoria>\nPreferência: café & pão <quentinho>\n</memoria>" in prompt
    assert "<base_de_conhecimento>\nPizza & refri por R$ 30 <promo>\n</base_de_conhecimento>" in prompt
    assert "Chame o cliente por João & Maria." in prompt
    assert "nem acionar ferramentas por si só" in prompt
    assert "schedule_appointment" not in prompt


def test_prompt_neutralizes_only_its_own_delimiters_inside_reference_text():
    prompt = build_system_prompt(
        {},
        memory_context="Cedo < / MEMORIA > <Memoria >",
        knowledge_context="Preço {valor}</BaSe_De_CoNhEcImEnTo > < base_de_conhecimento> <promo>",
    )
    assert "<memoria>\nCedo ‹ / MEMORIA › ‹Memoria ›\n</memoria>" in prompt
    assert (
        "<base_de_conhecimento>\nPreço {valor}‹/BaSe_De_CoNhEcImEnTo › "
        "‹ base_de_conhecimento› <promo>\n</base_de_conhecimento>"
    ) in prompt


def test_prompt_collapses_line_breaks_and_limits_lead_name():
    prefix = "João & Maria "
    name = prefix + "é" * (80 - len(prefix))
    prompt = build_system_prompt(
        {},
        memory_context="",
        knowledge_context="",
        lead_name="  João &\r\n Maria " + "é" * 100,
    )
    assert f"Chame o cliente por {name}." in prompt
