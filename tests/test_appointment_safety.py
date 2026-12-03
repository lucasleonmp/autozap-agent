from datetime import date, datetime, timezone

import pytest

import agent.tools as tools_module
from agent.calendar_time import CALENDAR_TZ, local_to_utc, parse_db_timestamp
from fake_supabase import FakeSupabase


WORKSPACE = "workspace"
LEAD = "lead"
MONDAY = "2030-01-07"
PROFESSIONAL = {
    "member_id": "ana", "name": "Ana", "appointment_duration_minutes": 30,
    "working_hours": {"mon": [{"start": "09:00", "end": "17:00"}]},
}
ENABLED = ["check_appointments", "check_availability", "schedule_appointment", "cancel_reschedule"]


@pytest.fixture(autouse=True)
def freeze_clock(monkeypatch):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2030, 1, 7, 2, 0, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(tools_module, "datetime", FrozenDatetime)


def app_tools(db):
    return {t.name: t for t in tools_module.create_tools(db, WORKSPACE, LEAD, enabled_tools=ENABLED)}


def appointment(row_id="one", **fields):
    return {
        "id": row_id, "workspace_id": WORKSPACE, "lead_id": LEAD,
        "title": "Consulta — Ana", "status": "scheduled",
        "start_time": "2030-01-07T13:00:00+00:00", "end_time": "2030-01-07T13:45:00+00:00",
        "professional_member_id": "ana",
        **fields,
    }


@pytest.mark.parametrize("title", ["", "consulta", "limpeza"])
def test_cancel_requires_a_unique_match(title):
    db = FakeSupabase({"appointments": [appointment(), appointment("two", title="Consulta de retorno")]})
    result = app_tools(db)["cancel_reschedule"].invoke({"action": "cancel", "appointment_title": title})
    assert "Qual destes" in result
    assert "Consulta — Ana" in result and "Consulta de retorno" in result
    assert db.writes == []


def test_cancel_with_no_match_does_not_use_the_only_appointment():
    db = FakeSupabase({"appointments": [appointment()]})
    result = app_tools(db)["cancel_reschedule"].invoke({"action": "cancel", "appointment_title": "limpeza"})
    assert "Qual destes" in result
    assert db.writes == []


def test_cancel_refuses_truncated_appointment_list_after_one_query():
    rows = [appointment("000")]
    rows.extend(appointment(f"a{i}", title=f"Outro {i}") for i in range(49))
    rows.append(appointment("zzz"))
    db = FakeSupabase({"appointments": rows})

    result = app_tools(db)["cancel_reschedule"].invoke({
        "action": "cancel", "appointment_title": "Consulta — Ana",
    })

    assert "mais de 50 agendamentos futuros" in result
    assert len(db.queries) == 1
    assert db.writes == []


def test_cancel_with_single_match_changes_only_the_intended_appointment():
    rows = [appointment(), appointment("two", title="Limpeza"), appointment("other", workspace_id="other")]
    db = FakeSupabase({"appointments": rows})
    result = app_tools(db)["cancel_reschedule"].invoke({"action": "cancel", "appointment_title": "limpeza"})
    assert "Agendamento cancelado: Limpeza" in result
    assert [row["status"] for row in rows] == ["scheduled", "cancelled", "scheduled"]


def test_reschedule_preserves_duration_and_professional_and_ignores_own_slot():
    target = appointment()
    other = appointment("other", lead_id="other", professional_member_id="bia")
    db = FakeSupabase({"appointments": [target, other]}, professionals=[PROFESSIONAL])
    result = app_tools(db)["cancel_reschedule"].invoke({
        "action": "reschedule", "new_date": MONDAY, "new_time": "10:15",
    })
    assert "reagendado" in result
    assert target["status"] == "rescheduled"
    assert target["professional_member_id"] == "ana"
    assert target["start_time"] == "2030-01-07T13:15:00+00:00"
    assert target["end_time"] == "2030-01-07T14:00:00+00:00"


@pytest.mark.parametrize(("day", "clock", "message"), [
    (MONDAY, "11:00", "OCUPADO"),
    (MONDAY, "16:30", "fora do expediente"),  # 45 min extends past closing
    ("2030-01-08", "10:00", "não atende"),
    ("2030-01-06", "19:00", "já passou"),
])
def test_reschedule_refuses_unavailable_slots(day, clock, message):
    conflict = appointment("busy", lead_id="other", start_time="2030-01-07T14:00:00Z",
                           end_time="2030-01-07T15:00:00Z")
    db = FakeSupabase({"appointments": [appointment(), conflict]}, professionals=[PROFESSIONAL])
    result = app_tools(db)["cancel_reschedule"].invoke({
        "action": "reschedule", "new_date": day, "new_time": clock,
    })
    assert message in result
    assert db.writes == []


def test_check_and_book_apply_the_same_shared_agenda_hours():
    db = FakeSupabase()
    tools = app_tools(db)
    for name in ("check_availability", "schedule_appointment"):
        assert "fora do expediente" in tools[name].invoke({"date": MONDAY, "time": "18:30"})
    assert not db.writes
    assert "DISPONÍVEL" in tools["check_availability"].invoke({"date": MONDAY, "time": "08:00"})
    assert "criado com sucesso" in tools["schedule_appointment"].invoke({"date": MONDAY, "time": "08:00"})
    assert db.tables["appointments"][0]["start_time"] == "2030-01-07T11:00:00+00:00"


def test_failed_professionals_query_cannot_be_treated_as_empty_agenda():
    db = FakeSupabase({"appointments": [appointment()]}, fail_table="get_bookable_professionals")
    tools = app_tools(db)
    for name in ("check_availability", "schedule_appointment"):
        result = tools[name].invoke({"date": MONDAY, "time": "10:00"})
        assert "temporariamente indisponível" in result
    assert "temporariamente indisponível" in tools["list_professionals"].invoke({})
    assert "temporariamente indisponível" in tools["cancel_reschedule"].invoke({
        "action": "reschedule", "new_date": MONDAY, "new_time": "10:00",
    })
    assert db.writes == []


def test_check_appointments_uses_previous_local_day_for_early_utc_and_has_no_query_parameter():
    midnight_utc = appointment(start_time="2030-01-08T01:30:00Z")
    tool = app_tools(FakeSupabase({"appointments": [midnight_utc]}))["check_appointments"]
    assert tool.args == {}
    assert "07/01 às 22:30" in tool.invoke({})


def test_sao_paulo_conversion_applies_historical_dst_and_aware_input():
    now = parse_db_timestamp("2018-12-01T02:30:00Z").astimezone(CALENDAR_TZ)
    assert now.isoformat() == "2018-12-01T00:30:00-02:00"
    assert local_to_utc(date(2018, 12, 1), "00:30").isoformat() == "2018-12-01T02:30:00+00:00"
