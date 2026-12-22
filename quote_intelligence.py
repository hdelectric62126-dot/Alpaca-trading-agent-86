"""Batch Level-1 quote intelligence for execution-quality checks.

Uses Alpaca's latest best bid/ask quote endpoint through alpaca-py. It prefers
the consolidated SIP feed and falls back to IEX when SIP entitlement is unavailable.
The module never submits orders. It validates quote freshness and computes spread
cost in basis points for the decision engine and slippage journal.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import math

from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockLatestQuoteRequest


@dataclass(frozen=True)
class QuoteMetrics:
    symbol: str
    available: bool
    reason: str
    bid: float | None
    ask: float | None
    mid: float | None
    spread_bps: float | None
    timestamp: datetime | None
    feed: str | None = None


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class LevelOneQuoteAgent:
    def __init__(self, client, *, max_age_seconds=120, feed=DataFeed.SIP,
                 fallback_feed=DataFeed.IEX):
        self.client = client
        self.max_age_seconds = int(max_age_seconds)
        self.feed = feed
        self.fallback_feed = fallback_feed

    @staticmethod
    def _feed_name(feed):
        return str(getattr(feed, "value", feed)).lower()

    def _validate(self, symbol, quote, now, *, feed):
        if quote is None:
            return QuoteMetrics(symbol, False, "quote missing", None, None, None, None, None, feed)

        bid = getattr(quote, "bid_price", None)
        ask = getattr(quote, "ask_price", None)
        timestamp = getattr(quote, "timestamp", None)
        if not _finite(bid) or not _finite(ask) or float(bid) <= 0 or float(ask) <= 0:
            return QuoteMetrics(symbol, False, "invalid bid/ask", None, None, None, None, timestamp, feed)
        bid, ask = float(bid), float(ask)
        if ask < bid:
            return QuoteMetrics(symbol, False, "crossed quote", bid, ask, None, None, timestamp, feed)
        mid = (bid + ask) / 2.0
        spread_bps = ((ask - bid) / mid) * 10000.0 if mid > 0 else None

        if timestamp is None:
            return QuoteMetrics(symbol, False, "quote timestamp missing", bid, ask, mid, spread_bps, None, feed)
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError:
                return QuoteMetrics(symbol, False, "malformed quote timestamp", bid, ask, mid, spread_bps, None, feed)
        if not isinstance(timestamp, datetime) or timestamp.tzinfo is None or timestamp.utcoffset() is None:
            return QuoteMetrics(symbol, False, "quote timestamp has no timezone", bid, ask, mid, spread_bps, None, feed)
        timestamp = timestamp.astimezone(timezone.utc)
        age = (now - timestamp).total_seconds()
        if age < -5:
            return QuoteMetrics(symbol, False, "quote timestamp is in the future", bid, ask, mid, spread_bps, timestamp, feed)
        if age > self.max_age_seconds:
            return QuoteMetrics(symbol, False, f"quote is stale by {age:.0f}s", bid, ask, mid, spread_bps, timestamp, feed)
        return QuoteMetrics(
            symbol, True, f"level-1 quote passed via {feed}",
            bid, ask, mid, spread_bps, timestamp, feed
        )

    def fetch(self, symbols, *, now=None):
        fixed_now = now
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        normalized = list(dict.fromkeys(
            str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()
        ))
        if not normalized:
            return {}

        feeds = [self.feed]
        if self.fallback_feed is not None and self.fallback_feed != self.feed:
            feeds.append(self.fallback_feed)

        result = {}
        remaining = normalized
        for feed in feeds:
            if not remaining:
                break
            request = StockLatestQuoteRequest(symbol_or_symbols=remaining, feed=feed)
            try:
                quotes = self.client.get_stock_latest_quote(request)
                if not hasattr(quotes, "get"):
                    raise ValueError("invalid quote response")
            except Exception as exc:
                for symbol in remaining:
                    if symbol not in result:
                        result[symbol] = QuoteMetrics(symbol, False,
                            "level-1 quote request failed: " + type(exc).__name__,
                            None, None, None, None, None, self._feed_name(feed))
                continue
            # An API response can be newer than the request start time.
            response_now = fixed_now or datetime.now(timezone.utc)
            for symbol in remaining:
                checked = self._validate(symbol, quotes.get(symbol), response_now, feed=self._feed_name(feed))
                result[symbol] = checked
            # A successful SIP request may contain missing/stale individual names.
            # Preserve valid consolidated quotes and retry only unavailable names.
            remaining = [symbol for symbol in remaining if not result[symbol].available]
        return result


def entry_quote_rejection(quote, reference_price, *, now, max_age_seconds,
                          max_spread_bps, max_dislocation_pct, extended=False, expected_feed=None):
    """Same entry constraints at initial check and immediately before qualification."""
    if quote is None or not quote.available:
        return quote.reason if quote is not None else "quote missing"
    stamp = quote.timestamp
    if not isinstance(stamp, datetime) or stamp.tzinfo is None or stamp.utcoffset() is None:
        return "quote timestamp unavailable"
    age = (now - stamp).total_seconds()
    if not -5 <= age <= max_age_seconds:
        return "quote no longer fresh"
    feed = str(quote.feed or "").lower()
    if expected_feed is not None and feed != str(getattr(expected_feed, "value", expected_feed)).lower():
        return "quote and completed bar feed mismatch"
    if feed not in ({"sip", "iex", "boats"} if extended else {"sip", "iex"}):
        return "quote feed not executable"
    if not all(_finite(v) and float(v) > 0 for v in (quote.bid, quote.ask, quote.mid, reference_price)) or quote.ask < quote.bid:
        return "invalid executable prices"
    if not _finite(quote.spread_bps) or quote.spread_bps < 0:
        return "spread unavailable"
    if (feed == "sip" or extended) and quote.spread_bps > max_spread_bps:
        return f"{feed} spread {quote.spread_bps:.2f}bps exceeds {max_spread_bps:.1f}bps"
    reference = quote.mid if feed == "sip" else quote.ask
    dislocation = abs(float(reference) / float(reference_price) - 1.0)
    if dislocation > max_dislocation_pct:
        return f"{feed} quote reference differs {dislocation*100:.2f}% from last completed bar"
    return None



def prefilter_entry_quotes(opportunities, quotes, *, now, max_age_seconds,
                           max_spread_bps, max_dislocation_pct, expected_feed,
                           extended=False, extra_check=None):
    """Return rejection reasons before the router limits full-review candidates."""
    rejected = {}
    for item in opportunities:
        quote = quotes.get(item.symbol)
        reason = entry_quote_rejection(quote, item.price, now=now,
            max_age_seconds=max_age_seconds, max_spread_bps=max_spread_bps,
            max_dislocation_pct=max_dislocation_pct, extended=extended,
            expected_feed=expected_feed)
        if not reason and extra_check is not None and not extra_check(quote):
            reason = "extended session quote not eligible"
        if reason:
            rejected[item.symbol] = reason
    return rejected
