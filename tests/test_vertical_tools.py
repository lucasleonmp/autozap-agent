from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import agent.rider_tools as rider
import agent.stay_tools as stay
from fake_supabase import FakeSupabase


WORKSPACE = "workspace"
LEAD = "lead"
TODAY = "2030-01-06"  # At 02:00 UTC on Jan 7, São Paulo is still on Jan 6.
TOMORROW = "2030-01-07"
LATER = "2030-01-08"
STAY_ARGS = {
    "unit_name": "Suíte", "check_in": TODAY, "check_out": LATER,
    "guest_name": "Ana", "guests": 1,
}
RIDE_ARGS = {"origin": "Rua A", "destination": "Rua B"}


@pytest.fixture(autouse=True)
def local_clock(monkeypatch):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2030, 1, 7, 2, 0, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(stay, "datetime", FrozenDatetime)
    monkeypatch.setattr(rider, "datetime", FrozenDatetime)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)


@pytest.mark.parametrize("name", ["quote_ride", "request_ride"])
def test_rider_pricing_query_failure_refuses_to_use_defaults(monkeypatch, name):
    monkeypatch.setattr(rider, "_distance", lambda *_: (10.0, 20))
    db = FakeSupabase(fail_table="rider_pricing_rules")
    result = rider.create_rider_tools(db, WORKSPACE, LEAD)[name].invoke(RIDE_ARGS)
    assert "Não foi possível calcular o preço" in result
    assert not db.writes


def test_rider_uses_defaults_when_pricing_query_is_empty(monkeypatch):
    monkeypatch.setattr(rider, "_distance", lambda *_: (10.0, 20))
    db = FakeSupabase({"rider_drivers": [{
        "id": "driver", "workspace_id": WORKSPACE, "vehicle_type": "car", "is_online": True, "active": True,
    }]})
    tools = rider.create_rider_tools(db, WORKSPACE, LEAD)
    assert "R$ 30.00" in tools["quote_ride"].invoke(RIDE_ARGS)
    result = tools["request_ride"].invoke({**RIDE_ARGS, "payment_method": "pix"})
    assert "Corrida solicitada" in result
    assert "Não foi possível gerar o Pix" in result
    assert db.tables["rider_rides"][0]["price"] == 30


@pytest.mark.parametrize("distance", [None, (float("nan"), 20)])
def test_rider_does_not_request_ride_without_calculated_distance(monkeypatch, distance):
    monkeypatch.setattr(rider, "_distance", lambda *_: distance)
    db = FakeSupabase()
    tool = rider.create_rider_tools(db, WORKSPACE, LEAD)["request_ride"]
    assert "A corrida não foi solicitada" in tool.invoke(RIDE_ARGS)
    assert db.writes == []


def test_rider_refuses_non_finite_price(monkeypatch):
    monkeypatch.setattr(rider, "_distance", lambda *_: (10.0, 20))
    db = FakeSupabase({"rider_pricing_rules": [{
        "workspace_id": WORKSPACE, "vehicle_type": "car", "active": True,
        "base_fare": 10, "per_km": float("inf"),
    }]})
    assert "A corrida não foi solicitada" in rider.create_rider_tools(
        db, WORKSPACE, LEAD,
    )["request_ride"].invoke(RIDE_ARGS)
    assert not db.writes


def stay_db(*, unit=None, reservations=None, overrides=None, blocks=None):
    return FakeSupabase({
        "stay_units": [{
            "id": "suite", "workspace_id": WORKSPACE, "name": "Suíte", "active": True,
            "base_rate": 100, "capacity": 2, "min_nights": 1,
            "stay_properties": {"active": True, "workspace_id": WORKSPACE},
            **(unit or {}),
        }],
        "stay_reservations": reservations or [],
        "stay_rate_overrides": overrides or [],
        "stay_blocks": blocks or [],
    })


def reservation(**fields):
    return {
        "id": "original", "workspace_id": WORKSPACE, "lead_id": LEAD, "unit_id": "suite",
        "status": "pending", "hold_expires_at": "2030-01-07T12:00:00Z", "guests": 1,
        "check_in": TODAY, "check_out": LATER, "total_amount": 200, "deposit_amount": 60,
        "stay_units": {"name": "Suíte", "workspace_id": WORKSPACE},
        **fields,
    }


@pytest.mark.parametrize(("change", "message"), [
    ({"guests": 0}, "pelo menos 1 hóspede"),
    ({"guests": 3}, "até 2 hóspede"),
    ({"check_in": "2030-01-05"}, "já passou"),
    ({"check_out": TODAY}, "Datas inválidas"),
])
def test_create_stay_revalidates_dates_and_guest_count(change, message):
    db = stay_db()
    tool = stay.create_stay_tools(db, WORKSPACE, LEAD)["create_stay_reservation"]
    assert message in tool.invoke({**STAY_ARGS, **change})
    assert db.writes == []


@pytest.mark.parametrize("rate", [-50, 0, 0.01, float("inf"), float("nan")])
def test_create_stay_refuses_nonpositive_or_nonfinite_amounts(rate):
    db = stay_db(unit={"base_rate": rate})
    dates = {**STAY_ARGS, "check_out": TOMORROW}
    result = stay.create_stay_tools(db, WORKSPACE, LEAD)["create_stay_reservation"].invoke(dates)
    assert "valor da estadia" in result and "inválido" in result
    assert db.writes == []


def test_minimum_nights_applies_to_availability_quote_and_creation():
    db = stay_db(overrides=[{
        "workspace_id": WORKSPACE, "unit_id": "suite", "start_date": TODAY,
        "end_date": LATER, "rate": 150, "min_nights": 3,
    }])
    tools = stay.create_stay_tools(db, WORKSPACE, LEAD)
    dates = {"check_in": TODAY, "check_out": LATER}
    assert "Nenhuma unidade disponível" in tools["check_stay_availability"].invoke(dates)
    assert "mínimo de 3 noites" in tools["quote_stay"].invoke({**dates, "unit_name": "Suíte"})
    assert "mínimo de 3 noites" in tools["create_stay_reservation"].invoke(STAY_ARGS)
    assert db.writes == []


@pytest.mark.parametrize("fields", [
    {"hold_expires_at": "2030-01-07T12:00:00Z"},
    {"hold_expires_at": None},
    {"status": "confirmed", "hold_expires_at": "2029-01-01T02:00:00Z"},
])
def test_create_stay_refuses_overlapping_active_reservation(fields):
    db = stay_db(reservations=[reservation(**fields)])
    tool = stay.create_stay_tools(db, WORKSPACE, LEAD)["create_stay_reservation"]
    assert "não está disponível" in tool.invoke(STAY_ARGS)
    assert db.writes == []


def test_create_stay_refuses_blocked_dates():
    db = stay_db(blocks=[{
        "id": "blocked", "workspace_id": WORKSPACE, "unit_id": "suite",
        "start_date": TOMORROW, "end_date": TOMORROW,
    }])
    tools = stay.create_stay_tools(db, WORKSPACE, LEAD)
    assert "não está disponível" in tools["create_stay_reservation"].invoke(STAY_ARGS)
    assert db.writes == []


def test_stay_treats_expired_holds_as_free_and_says_when_pix_is_missing():
    expired = reservation(hold_expires_at="2030-01-07T02:00:00Z", payment_id="invoice")
    db = stay_db(reservations=[expired])
    db.tables["invoices"] = [
        {"id": "invoice", "workspace_id": WORKSPACE, "status": "pending"},
        {"id": "invoice", "workspace_id": "other", "status": "pending"},
    ]
    tools = stay.create_stay_tools(db, WORKSPACE, LEAD)
    quote = tools["quote_stay"].invoke({"unit_name": "Suíte", "check_in": TODAY, "check_out": LATER})
    assert "TOTAL: R$ 200.00" in quote and not db.writes
    result = tools["create_stay_reservation"].invoke(STAY_ARGS)
    assert "Reserva criada" in result and "Não foi possível gerar o Pix" in result
    assert expired["status"] == expired["deposit_status"] == "expired"
    assert db.tables["invoices"][0]["status"] == "canceled"
    assert db.tables["invoices"][1]["status"] == "pending"
    assert db.tables["stay_reservations"][1]["deposit_amount"] == 60


def test_stay_invoice_without_payment_details_does_not_claim_pix_was_sent(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://supabase.test")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "dummy-key")
    client = MagicMock()
    client.__enter__.return_value.post.return_value = SimpleNamespace(
        is_success=True, content=b"{}", json=lambda: {"invoice": {"id": "invoice"}},
    )
    monkeypatch.setattr(stay.httpx, "Client", MagicMock(return_value=client))
    db = stay_db()
    result = stay.create_stay_tools(db, WORKSPACE, LEAD)["create_stay_reservation"].invoke(STAY_ARGS)
    assert "Não foi possível gerar o Pix" in result
    assert "enviada" not in result
    assert db.tables["stay_reservations"][0]["payment_id"] == "invoice"


def test_stay_reschedule_recalculates_deposit_with_new_nightly_rates():
    target = reservation()
    db = stay_db(reservations=[target], overrides=[{
        "workspace_id": WORKSPACE, "unit_id": "suite", "start_date": LATER,
        "end_date": "2030-01-10", "rate": 160, "min_nights": 2,
    }])
    result = stay.create_stay_tools(db, WORKSPACE, LEAD)["manage_stay_reservation"].invoke({
        "action": "reschedule", "new_check_in": TOMORROW, "new_check_out": "2030-01-10",
    })
    assert "Reserva remarcada" in result
    assert target["total_amount"] == 420
    assert target["nightly_rate"] == 140
    assert target["deposit_amount"] == 126
