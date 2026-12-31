"""Read-only broker evidence for agent orders submitted in the current ET session.

No order mutation, account credentials, order identifiers or P/L are logged.
A saturated or malformed response is explicitly unavailable, not zero activity.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest
from market_sessions import day_start


class PaperOrderAudit:
    LIMIT = 500

    def __init__(self, trading, interval_seconds=3600):
        self.trading = trading
        self.interval_seconds = interval_seconds
        self.last_attempt = None

    def check(self, now, monotonic):
        if self.last_attempt is not None and monotonic - self.last_attempt < self.interval_seconds:
            return None
        self.last_attempt = monotonic
        try:
            if now.tzinfo is None or now.utcoffset() is None:
                raise ValueError("naive clock")
            now = now.astimezone(timezone.utc)
            start = day_start(now)
            orders = self.trading.get_orders(filter=GetOrdersRequest(
                status=QueryOrderStatus.ALL, limit=self.LIMIT,
                after=start - timedelta(microseconds=1),
                until=now + timedelta(microseconds=1), nested=False,
            ))
            if not isinstance(orders, list) or len(orders) >= self.LIMIT:
                raise ValueError("incomplete response")
            ids = set()
            counts = dict(orders=0, buy_orders=0, sell_orders=0,
                          orders_with_fill=0, fully_filled=0,
                          partial_or_terminal_with_fill=0, rejected=0, canceled=0)
            for order in orders:
                order_id = str(order.id)
                client_id = order.client_order_id
                submitted = order.submitted_at
                if (not order.id or order_id in ids or not isinstance(client_id, str)
                        or submitted is None or submitted.tzinfo is None or submitted.utcoffset() is None
                        or not start <= submitted <= now):
                    raise ValueError("invalid identity or timestamp")
                ids.add(order_id)
                if not client_id.startswith("agent86-"):
                    continue
                side = str(getattr(order.side, "value", order.side))
                status = str(getattr(order.status, "value", order.status))
                if side not in ("buy", "sell") or not status or order.filled_qty is None:
                    raise ValueError("invalid order fields")
                filled_qty = Decimal(str(order.filled_qty))
                if not filled_qty.is_finite() or filled_qty < 0 or (status == "filled" and filled_qty == 0):
                    raise ValueError("invalid fill quantity")
                counts["orders"] += 1
                counts[side + "_orders"] += 1
                if filled_qty > 0:
                    counts["orders_with_fill"] += 1
                    key = "fully_filled" if status == "filled" else "partial_or_terminal_with_fill"
                    counts[key] += 1
                counts["rejected"] += int(status == "rejected")
                counts["canceled"] += int(status == "canceled")
            print("[PAPER BROKER AUDIT] complete=true "
                  f"since={start.isoformat()} as_of={now.isoformat()} "
                  + " ".join(f"{k}={v}" for k, v in counts.items()))
            return counts
        except Exception as exc:
            # Diagnostic only. Do not change trading guards, journal, or broker state;
            # do not print exception text, which can contain sensitive details.
            print(f"[PAPER BROKER AUDIT] complete=false error={type(exc).__name__}")
            return None
