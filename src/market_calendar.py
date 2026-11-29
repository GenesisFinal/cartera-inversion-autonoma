"""Argentine BYMA trading hours and holiday calendar guard."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Dict, Any

from src.utils import ART_TZ, load_config, now_art


class MarketCalendar:
    """Validates BYMA operating windows (11:00-17:00 ART, Mon-Fri, non-holidays)."""

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        cfg = config or load_config("portfolio_config.json")
        mh = cfg.get("market_hours", {})
        self.weekdays = set(mh.get("weekdays", [0, 1, 2, 3, 4]))
        self.holidays = set(mh.get("holidays", []))
        open_h, open_m = map(int, mh.get("open_time", "11:00").split(":"))
        close_h, close_m = map(int, mh.get("close_time", "17:00").split(":"))
        self.open_time = time(open_h, open_m)
        self.close_time = time(close_h, close_m)

    def _to_art(self, dt: datetime | None) -> datetime:
        if dt is None:
            return now_art()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=ART_TZ)
        return dt.astimezone(ART_TZ)

    def is_trading_day(self, dt: datetime | None = None) -> bool:
        d = self._to_art(dt)
        return d.weekday() in self.weekdays and d.strftime("%Y-%m-%d") not in self.holidays

    def is_byma_open(self, dt: datetime | None = None) -> bool:
        d = self._to_art(dt)
        if not self.is_trading_day(d):
            return False
        t = d.time()
        return self.open_time <= t <= self.close_time

    def last_valid_byma_session(self, dt: datetime | None = None) -> datetime:
        """Return the timestamp of the most recent valid BYMA market session."""
        d = self._to_art(dt)
        if self.is_byma_open(d):
            return d
        if self.is_trading_day(d) and d.time() > self.close_time:
            return d.replace(hour=16, minute=45, second=0, microsecond=0)
        cursor = d.date() - timedelta(days=1)
        for _ in range(15):
            cand = datetime(cursor.year, cursor.month, cursor.day, 16, 45, 0, tzinfo=ART_TZ)
            if self.is_trading_day(cand):
                return cand
            cursor -= timedelta(days=1)
        return d.replace(hour=16, minute=45, second=0, microsecond=0)

    def next_byma_open(self, dt: datetime | None = None) -> datetime:
        """Return the next BYMA opening timestamp (11:05 ART)."""
        d = self._to_art(dt)
        if self.is_trading_day(d) and d.time() < self.open_time:
            return d.replace(hour=11, minute=5, second=0, microsecond=0)
        cursor = d.date() + timedelta(days=1)
        for _ in range(15):
            cand = datetime(cursor.year, cursor.month, cursor.day, 11, 5, 0, tzinfo=ART_TZ)
            if self.is_trading_day(cand):
                return cand
            cursor += timedelta(days=1)
        return d + timedelta(days=1)

    def status_summary(self, dt: datetime | None = None) -> Dict[str, Any]:
        d = self._to_art(dt)
        is_open = self.is_byma_open(d)
        return {
            "checked_at_art": d.isoformat(),
            "is_byma_open": is_open,
            "is_trading_day": self.is_trading_day(d),
            "last_valid_session_art": self.last_valid_byma_session(d).isoformat(),
            "next_open_art": self.next_byma_open(d).isoformat(),
            "schedule_window": f"{self.open_time.strftime('%H:%M')}-{self.close_time.strftime('%H:%M')} ART",
        }
