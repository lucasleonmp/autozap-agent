"""The calendar uses São Paulo civil time and stores UTC instants."""

from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo


CALENDAR_TZ = ZoneInfo("America/Sao_Paulo")


def parse_db_timestamp(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    return instant if instant.tzinfo is not None else instant.replace(tzinfo=timezone.utc)


def local_to_utc(day: date, clock: str) -> datetime:
    local_time = time.fromisoformat(clock)
    if local_time.tzinfo is not None:
        raise ValueError("Expected a local clock time")
    return datetime.combine(day, local_time, tzinfo=CALENDAR_TZ).astimezone(timezone.utc)
