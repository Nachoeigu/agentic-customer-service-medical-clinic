"""Timezone-aware time helpers.

All timestamps are stored as ISO-8601 UTC strings; everything a patient sees is
rendered in the clinic's local timezone.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from clinic_agent.errors import ValidationError

DATE_FORMAT = "%Y-%m-%d"
TIME_FORMAT = "%H:%M"


def tzinfo(name: str) -> ZoneInfo:
    return ZoneInfo(name)


def now_utc() -> datetime:
    return datetime.now(UTC)


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value.strip(), DATE_FORMAT).date()
    except (ValueError, AttributeError) as exc:
        raise ValidationError("Dates must be written as YYYY-MM-DD.") from exc


def parse_time(value: str) -> time:
    try:
        parsed = datetime.strptime(value.strip(), TIME_FORMAT).time()
    except (ValueError, AttributeError) as exc:
        raise ValidationError("Times must be written as HH:MM (24-hour).") from exc
    if parsed.minute not in (0, 30):
        raise ValidationError("Appointments start every 30 minutes (for example 09:00 or 09:30).")
    return parsed


def to_utc(day: date, at: time, tz: ZoneInfo) -> datetime:
    return datetime.combine(day, at, tzinfo=tz).astimezone(UTC)


def day_bounds_utc(day: date, tz: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time.min, tzinfo=tz).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=tz).astimezone(UTC)
    return start, end


def to_storage(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="minutes")


def from_storage(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def format_moment(value: datetime, tz: ZoneInfo) -> str:
    return value.astimezone(tz).strftime("%A, %Y-%m-%d at %H:%M")


def format_time(value: datetime, tz: ZoneInfo) -> str:
    return value.astimezone(tz).strftime("%H:%M")


def format_day(day: date) -> str:
    return day.strftime("%A, %Y-%m-%d")
