"""Paper-only extended equity sessions; broker calendar is authoritative.

No session is inferred from weekdays alone. Overnight requires the next
regular trading date in Alpaca's calendar. All windows are Eastern/DST-aware.
"""
from dataclasses import dataclass
from datetime import datetime, date, time, timedelta, timezone
from zoneinfo import ZoneInfo
from alpaca.trading.requests import GetCalendarRequest

ET = ZoneInfo('America/New_York')

@dataclass(frozen=True)
class ExtendedSession:
    name: str
    start: datetime
    end: datetime
    trade_date: date

    def contains(self, stamp):
        return stamp is not None and stamp.tzinfo is not None and self.start <= stamp < self.end

    @property
    def prefix(self):
        return f'extended:{self.name}:'


def day_start(now):
    local = now.astimezone(ET)
    day = local.date() if local.hour >= 20 else local.date() - timedelta(days=1)
    return datetime.combine(day, time(20), ET).astimezone(timezone.utc)


class ExtendedSessionCalendar:
    def __init__(self, trading):
        self.trading = trading
        self.checked = None
        self.days = {}

    def resolve(self, now):
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError('session time must be timezone aware')
        local = now.astimezone(ET)
        today = local.date()
        # Refresh each Eastern day; retry failed calls without opening entries.
        if self.checked != today:
            rows = self.trading.get_calendar(filters=GetCalendarRequest(start=today, end=today + timedelta(days=1)))
            self.days = {row.date: row for row in rows}
            self.checked = today
        t = local.time().replace(tzinfo=None)
        four, twenty = time(4), time(20)
        if t >= twenty or t < four:
            trade_date = today + timedelta(days=1) if t >= twenty else today
            if trade_date not in self.days:
                return None
            prior = trade_date - timedelta(days=1)
            # No Friday or Saturday night session, even if a malformed calendar says otherwise.
            if prior.weekday() in (4, 5):
                return None
            return ExtendedSession('overnight', datetime.combine(prior, twenty, ET),
                                   datetime.combine(trade_date, four, ET), trade_date)
        row = self.days.get(today)
        if row is None:
            return None
        # Early closes have special postmarket schedules; do not guess those.
        regular_open = row.open.replace(tzinfo=ET) if row.open.tzinfo is None else row.open.astimezone(ET)
        regular_close = row.close.replace(tzinfo=ET) if row.close.tzinfo is None else row.close.astimezone(ET)
        if four <= t and local < regular_open:
            return ExtendedSession('premarket', datetime.combine(today, four, ET), regular_open, today)
        if regular_close.time() == time(16) and regular_close <= local < datetime.combine(today, twenty, ET):
            return ExtendedSession('after_hours', regular_close, datetime.combine(today, twenty, ET), today)
        return None


def asset_eligible(asset, session):
    """Raw broker asset object: require active tradeable listed fractional equity."""
    if not isinstance(asset, dict):
        return False
    if (asset.get('status') != 'active' or asset.get('tradable') is not True
            or asset.get('fractionable') is not True
            or asset.get('class') != 'us_equity'
            or asset.get('exchange') not in {'NYSE', 'NASDAQ', 'ARCA', 'AMEX', 'BATS'}):
        return False
    if session.name == 'overnight':
        attrs = asset.get('attributes') or []
        return ((asset.get('overnight_tradable') is True or 'overnight_tradable' in attrs)
                and (asset.get('overnight_halted') is False or (isinstance(attrs, list) and 'overnight_tradable' in attrs))
                and asset.get('overnight_halted') is not True and 'overnight_halted' not in attrs)
    return True
