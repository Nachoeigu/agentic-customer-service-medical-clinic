from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from clinic_agent.errors import ValidationError
from clinic_agent.timeutil import day_bounds_utc, parse_date, parse_time, tzinfo

LA = ZoneInfo("America/Los_Angeles")


def test_day_bounds_handle_spring_forward() -> None:
    start, end = day_bounds_utc(date(2026, 3, 8), LA)
    assert end - start == timedelta(hours=23)


def test_day_bounds_handle_fall_back() -> None:
    start, end = day_bounds_utc(date(2026, 11, 1), LA)
    assert end - start == timedelta(hours=25)


def test_day_bounds_cover_local_midnight() -> None:
    start, end = day_bounds_utc(date(2026, 12, 7), LA)
    assert start == datetime(2026, 12, 7, 8, 0, tzinfo=ZoneInfo("UTC"))
    assert end == datetime(2026, 12, 8, 8, 0, tzinfo=ZoneInfo("UTC"))


def test_date_and_time_parsing() -> None:
    assert parse_date("2026-12-07") == date(2026, 12, 7)
    assert parse_time("09:30").minute == 30
    with pytest.raises(ValidationError):
        parse_date("07/12/2026")
    with pytest.raises(ValidationError):
        parse_time("09:15")


def test_timezone_helper() -> None:
    assert tzinfo("America/Los_Angeles") == LA
