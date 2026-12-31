"""Fetch the watchlist together and isolate unusable data by symbol."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import time

import pandas as pd
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

@dataclass
class MarketSnapshot:
    bars: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)
    request_count: int = 0
    elapsed_seconds: float = 0.0
    transport_ok: bool = True
    skipped: tuple = ()


class MarketDataAgent:
    def __init__(self, client, *, lookback=30, max_age_seconds=180):
        if lookback < 2 or max_age_seconds <= 0:
            raise ValueError('Market data limits must be positive; lookback at least 2')
        self.client = client
        self.lookback = lookback
        self.max_age_seconds = max_age_seconds
        self._feed_cache = {}

    def select_feed(self, benchmarks, *, now=None, session=None, retry_seconds=900):
        """Probe consolidated *current* bars once per interval, not once per stock.

        No subscription is purchased. Use one feed for the entire scan and its
        execution quote; delayed SIP and indicative overnight data are never
        selected. BOATS is a separate overnight session.
        """
        if session is not None and session.name == 'overnight':
            return DataFeed.BOATS, 'overnight executable feed'
        key = session.name if session is not None else 'regular'
        mono = time.monotonic()
        cached = self._feed_cache.get(key)
        if cached and mono < cached[0]:
            return cached[1], cached[2]
        benchmarks = list(dict.fromkeys(benchmarks))
        if benchmarks:
            probe = self.fetch(benchmarks, now=now, session=session, feed=DataFeed.SIP)
            if probe.transport_ok and all(symbol in probe.bars for symbol in benchmarks):
                feed, reason = DataFeed.SIP, 'consolidated fresh bars verified'
            else:
                feed, reason = DataFeed.IEX, 'current SIP unavailable; IEX only'
        else:
            feed, reason = DataFeed.IEX, 'no benchmark to verify SIP'
        self._feed_cache[key] = (mono + retry_seconds, feed, reason)
        return feed, reason

    def record_feed_failure(self, *, session=None, retry_seconds=900):
        key = session.name if session is not None else 'regular'
        reason = 'SIP scan unavailable; IEX only'
        self._feed_cache[key] = (time.monotonic() + retry_seconds, DataFeed.IEX, reason)
        return DataFeed.IEX, reason

    def clean(self, bars, symbol, now, *, minimum_bars, session=None):
        if bars is None or bars.empty:
            raise ValueError('no bars returned')
        if isinstance(bars.index, pd.MultiIndex):
            try:
                bars = bars.xs(symbol, level=0)
            except KeyError as exc:
                raise ValueError('symbol missing from response') from exc
        if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
            raise ValueError('timestamps must have timezones')
        bars = bars.sort_index()
        bars = bars[~bars.index.duplicated(keep='last')]
        eastern = bars.index.tz_convert('America/New_York')
        current = pd.Timestamp(now)
        if current.tzinfo is None:
            raise ValueError('current time must have a timezone')
        minute = eastern.hour * 60 + eastern.minute
        mask = ((eastern.date == current.tz_convert('America/New_York').date())
                & (minute >= 570) & (minute < 960)
                & (bars.index < current.floor('min')))
        if session is not None:
            mask = ((bars.index >= pd.Timestamp(session.start)) & (bars.index < pd.Timestamp(session.end))
                    & (bars.index < current.floor('min')))
        bars = bars.loc[mask].tail(self.lookback)
        if len(bars) < minimum_bars:
            raise ValueError('insufficient completed session bars')
        if (current-bars.index[-1]).total_seconds() > self.max_age_seconds:
            raise ValueError('stale market data')
        # Validate only data shape and quality here; scoring stays in the scout.
        required = {'open', 'high', 'low', 'close', 'volume'}
        if not required.issubset(bars.columns):
            raise ValueError('missing OHLCV fields')
        numeric = bars[list(required)].astype(float)
        import numpy as np
        if (not np.isfinite(numeric.to_numpy()).all()
                or (numeric[['open', 'high', 'low', 'close']] <= 0).any().any()
                or (numeric.volume < 0).any() or numeric.volume.sum() <= 0):
            raise ValueError('invalid price or volume')
        if ((numeric.high < numeric[['open', 'close', 'low']].max(axis=1)).any()
                or (numeric.low > numeric[['open', 'close', 'high']].min(axis=1)).any()):
            raise ValueError('inconsistent high/low prices')
        return bars

    def fetch_for_cycle(self, symbols, *, benchmarks, held_symbols=(), now=None,
                        session=None, feed=DataFeed.IEX):
        """Probe extended-session benchmarks before spending requests on the universe.

        Held positions are always included in the probe for exit management.
        An incomplete probe can never authorize new extended-session entries.
        Regular-session scans keep the existing behavior.
        """
        if session is None:
            return self.fetch(symbols, held_symbols=held_symbols, now=now,
                              session=session, feed=feed)
        now = now or datetime.now(timezone.utc)
        symbols = list(dict.fromkeys(symbols))
        benchmarks = list(dict.fromkeys(benchmarks))
        probe_symbols = list(dict.fromkeys([*held_symbols, *benchmarks]))
        probe = self.fetch(probe_symbols, held_symbols=held_symbols, now=now,
                           session=session, feed=feed)
        if benchmarks and probe.transport_ok and all(s in probe.bars for s in benchmarks):
            snapshot = self.fetch(symbols, held_symbols=held_symbols, now=now,
                                  session=session, feed=feed)
            snapshot.request_count += probe.request_count
            snapshot.elapsed_seconds += probe.elapsed_seconds
            return snapshot
        probe.skipped = tuple(s for s in symbols if s not in probe_symbols)
        return probe

    def fetch(self, symbols, *, held_symbols=(), now=None, session=None, feed=DataFeed.IEX):
        now = now or datetime.now(timezone.utc)
        symbols = list(dict.fromkeys(symbols))
        snapshot = MarketSnapshot()
        if not symbols:
            return snapshot
        # Bound the 10,000-bar API page so large universes do not starve later symbols.
        chunk_size = max(1, min(35, 9000 // max(self.lookback * 3, 90)))
        if len(symbols) > chunk_size:
            for i in range(0, len(symbols), chunk_size):
                part = self.fetch(symbols[i:i+chunk_size], held_symbols=held_symbols, now=now,
                                  session=session, feed=feed)
                snapshot.bars.update(part.bars)
                snapshot.rejected.update(part.rejected)
                snapshot.request_count += part.request_count
                snapshot.elapsed_seconds += part.elapsed_seconds
                snapshot.transport_ok = snapshot.transport_ok and part.transport_ok
            return snapshot
        started = time.monotonic()
        request = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Minute,
                                   start=now-timedelta(minutes=max(self.lookback*3, 90)),
                                   end=now, feed=feed, limit=10000)
        snapshot.request_count = 1
        try:
            all_bars = self.client.get_stock_bars(request).df
        except Exception as exc:
            snapshot.transport_ok = False
            snapshot.rejected = {s: 'market data request failed: '+type(exc).__name__ for s in symbols}
        else:
            # A plain index cannot identify multiple symbols; do not reuse one
            # symbol's prices for the rest of the watchlist.
            if len(symbols) > 1 and not isinstance(all_bars.index, pd.MultiIndex):
                snapshot.rejected = {s: 'multi-symbol response missing symbol index' for s in symbols}
            else:
                for symbol in symbols:
                    try:
                        snapshot.bars[symbol] = self.clean(
                            all_bars, symbol, now,
                            minimum_bars=2 if symbol in held_symbols else max(10, self.lookback//2), session=session)
                    except (ValueError, KeyError, TypeError) as exc:
                        snapshot.rejected[symbol] = str(exc)
        snapshot.elapsed_seconds = round(time.monotonic()-started, 4)
        return snapshot


