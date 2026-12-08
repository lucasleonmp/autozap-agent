import pytest

import agent.tools as tools_module
from fake_supabase import FakeSupabase


WORKSPACE = "workspace"
OTHER_WORKSPACE = "other-workspace"
LEAD = "lead"


def lead_tool(db):
    tools = tools_module.create_tools(db, WORKSPACE, LEAD, enabled_tools=["create_update_lead"])
    return {t.name: t for t in tools}["create_update_lead"]


def make_db(tags=None, assignments=None):
    return FakeSupabase({
        "leads": [{"id": LEAD, "workspace_id": WORKSPACE, "metadata": {}, "status": "new"}],
        "lead_tags": tags or [],
        "lead_tag_assignments": assignments or [],
    })


def lead_tag_names(db, lead=LEAD):
    names = {t["id"]: t["name"] for t in db.tables["lead_tags"]}
    return sorted(names[a["tag_id"]] for a in db.tables["lead_tag_assignments"] if a["lead_id"] == lead)


def test_creates_tag_on_first_use_and_keeps_note():
    db = make_db()
    result = lead_tool(db).invoke({"temperature": "quente", "notes": "Quente: verba aprovada"})

    assert "etiqueta Quente" in result
    assert db.tables["lead_tags"] == [
        {"id": "new-0", "workspace_id": WORKSPACE, "name": "Quente", "color": "#ef4444"},
    ]
    assert db.tables["lead_tag_assignments"][0]["workspace_id"] == WORKSPACE
    assert lead_tag_names(db) == ["Quente"]
    assert db.tables["leads"][0]["metadata"]["notes"] == "Quente: verba aprovada"
    assert db.tables["leads"][0]["status"] == "new"


def test_reuses_existing_tag_with_other_casing():
    db = make_db(tags=[{"id": "t-quente", "workspace_id": WORKSPACE, "name": "QUENTE", "color": "#000"}])
    lead_tool(db).invoke({"temperature": "Quente"})

    assert len(db.tables["lead_tags"]) == 1
    assert db.tables["lead_tag_assignments"][0]["tag_id"] == "t-quente"


def test_switching_temperature_removes_only_the_old_temperature():
    db = make_db(
        tags=[
            {"id": "t-quente", "workspace_id": WORKSPACE, "name": "Quente"},
            {"id": "t-vip", "workspace_id": WORKSPACE, "name": "VIP"},
        ],
        assignments=[
            {"id": "a1", "workspace_id": WORKSPACE, "lead_id": LEAD, "tag_id": "t-quente"},
            {"id": "a2", "workspace_id": WORKSPACE, "lead_id": LEAD, "tag_id": "t-vip"},
            {"id": "a3", "workspace_id": WORKSPACE, "lead_id": "other-lead", "tag_id": "t-quente"},
        ],
    )
    lead_tool(db).invoke({"temperature": "frio"})

    assert lead_tag_names(db) == ["Frio", "VIP"]
    assert lead_tag_names(db, "other-lead") == ["Quente"]


def test_same_temperature_twice_does_not_duplicate():
    db = make_db()
    tool = lead_tool(db)
    tool.invoke({"temperature": "morno"})
    tool.invoke({"temperature": "MORNO"})

    assert len(db.tables["lead_tags"]) == 1
    assert len(db.tables["lead_tag_assignments"]) == 1


def test_never_uses_a_tag_from_another_workspace():
    db = make_db(tags=[{"id": "t-alheio", "workspace_id": OTHER_WORKSPACE, "name": "Quente"}])
    lead_tool(db).invoke({"temperature": "quente"})

    assignment = db.tables["lead_tag_assignments"][0]
    assert assignment["tag_id"] != "t-alheio"
    assert assignment["workspace_id"] == WORKSPACE
    assert {t["workspace_id"] for t in db.tables["lead_tags"] if t["id"] == assignment["tag_id"]} == {WORKSPACE}


@pytest.mark.parametrize("value", ["fervendo", "  "])
def test_invalid_temperature_is_ignored(value):
    db = make_db()
    result = lead_tool(db).invoke({"temperature": value, "name": "Ana"})

    assert db.tables["lead_tags"] == []
    assert db.tables["leads"][0]["name"] == "Ana"
    if value.strip():
        assert "quente, morno ou frio" in result


def test_tag_failure_still_saves_the_lead():
    db = make_db()
    db.fail_table = "lead_tags"
    result = lead_tool(db).invoke({"temperature": "quente", "notes": "motivo"})

    assert db.tables["leads"][0]["metadata"]["notes"] == "motivo"
    assert "Não foi possível marcar a etiqueta" in result
