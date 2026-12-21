"""Durable order intents and fill-confirmed accounting for paper orders."""

import math
import uuid
from datetime import datetime, timedelta, timezone

from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.common.exceptions import APIError


TERMINAL = {"filled", "canceled", "expired", "rejected"}


def value(obj, name, default=None):
    result = getattr(obj, name, default)
    return getattr(result, "value", result)


def terminal_without_fill(order):
    """A terminal zero-fill response is not a successful entry."""
    return str(value(order, 'status', '')) in TERMINAL and float(value(order, 'filled_qty', 0) or 0) == 0


class PaperExecution:
    def __init__(self, trading, journal):
        self.trading, self.journal = trading, journal
        self.db = journal.connection
        self.db.execute('''CREATE TABLE IF NOT EXISTS order_intents (
            client_id TEXT PRIMARY KEY, order_id TEXT, symbol TEXT NOT NULL,
            side TEXT NOT NULL, score INTEGER NOT NULL, entry_price REAL,
            notional REAL, quantity REAL, reference_price REAL, rationale TEXT,
            created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            filled_qty REAL DEFAULT 0, filled_price REAL, slippage_bps REAL,
            completed_at TEXT)''')
        columns = {row[1] for row in self.db.execute('PRAGMA table_info(order_intents)')}
        migrations = {
            'reference_price': 'REAL',
            'rationale': 'TEXT',
            'slippage_bps': 'REAL',
            'extended_hours': 'INTEGER NOT NULL DEFAULT 0',
            'limit_price': 'REAL',
        }
        for name, definition in migrations.items():
            if name not in columns:
                self.db.execute(f'ALTER TABLE order_intents ADD COLUMN {name} {definition}')
        self.db.commit()

    def pending(self):
        return self.db.execute("SELECT * FROM order_intents WHERE status = 'pending'").fetchall()

    def submit(self, symbol, side, *, score=0, notional=None, quantity=None,
               entry_price=None, reference_price=None, rationale=None, extended_hours=False, limit_price=None):
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError('Symbol is required')
        symbol = symbol.strip().upper()
        side = OrderSide(side).value
        if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 100:
            raise ValueError('Score must be an integer between 0 and 100')
        if (notional is None) == (quantity is None):
            raise ValueError('Provide exactly one of notional or quantity')
        for amount in (notional, quantity, entry_price, reference_price):
            if amount is not None and (isinstance(amount, bool) or not math.isfinite(float(amount)) or float(amount) <= 0):
                raise ValueError('Order amounts must be finite and positive')
        if side == 'sell' and (quantity is None or entry_price is None):
            raise ValueError('Sell requires quantity and entry basis')
        if rationale is not None and len(str(rationale)) > 2000:
            raise ValueError('Order rationale is too long')
        if any(row['symbol'] == symbol for row in self.pending()):
            raise RuntimeError(f"Unresolved order for {symbol}; refusing duplicate")
        client_id = 'agent86-' + uuid.uuid4().hex
        # Local model validation must finish before the durable intent exists.
        if extended_hours:
            if quantity is None or notional is not None or limit_price is None or not math.isfinite(float(limit_price)) or limit_price <= 0:
                raise ValueError('extended-hours orders require a positive limit and explicit quantity')
            request = LimitOrderRequest(symbol=symbol, side=OrderSide(side), time_in_force=TimeInForce.DAY,
                                        qty=quantity, limit_price=limit_price, extended_hours=True, client_order_id=client_id)
        else:
            if limit_price is not None:
                raise ValueError('limit price requires explicit extended-hours execution')
            request = MarketOrderRequest(symbol=symbol, side=OrderSide(side),
                                         time_in_force=TimeInForce.DAY,
                                         notional=notional, qty=quantity, client_order_id=client_id)
        # Commit before sending: an ambiguous timeout must never trigger another order.
        with self.db:
            self.db.execute('''INSERT INTO order_intents
                (client_id, symbol, side, score, entry_price, notional, quantity,
                 reference_price, rationale, created_at, extended_hours, limit_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (client_id, symbol, side, score, entry_price, notional, quantity,
                 reference_price, str(rationale) if rationale is not None else None,
                 datetime.now(timezone.utc).isoformat(), int(extended_hours), limit_price))
        try:
            order = self.trading.submit_order(order_data=request)
        except APIError as exc:
            # Only explicit request rejection is definitive. Duplicate IDs may
            # refer to accepted orders; timeouts/server errors remain pending.
            if exc.status_code in (400, 401, 403, 422) and not any(
                    word in str(exc).lower() for word in ('duplicate', 'client_order_id', 'timeout', 'timed out')):
                with self.db:
                    self.db.execute("UPDATE order_intents SET status='rejected', completed_at=? WHERE client_id=?",
                                    (datetime.now(timezone.utc).isoformat(), client_id))
            raise
        self._validate_identity(self.db.execute("SELECT * FROM order_intents WHERE client_id=?", (client_id,)).fetchone(), order)
        with self.db:
            self.db.execute("UPDATE order_intents SET order_id=? WHERE client_id=?",
                            (str(order.id), client_id))
        self.reconcile_one(client_id, order)
        return order

    def reconcile(self):
        healthy = True
        for row in self.pending():
            try:
                order = (self.trading.get_order_by_id(row['order_id']) if row['order_id']
                         else self.trading.get_order_by_client_id(row['client_id']))
                self._validate_identity(row, order)
                if not row['order_id']:
                    with self.db:
                        self.db.execute("UPDATE order_intents SET order_id=? WHERE client_id=?", (str(order.id), row['client_id']))
                self.reconcile_one(row['client_id'], order)
            except Exception as exc:
                healthy = False
                print(f"[RECONCILE] {row['symbol']} unresolved: {type(exc).__name__}; entries paused")
        return healthy

    @staticmethod
    def _validate_identity(row, order):
        order_id = value(order, 'id')
        if order_id is None or not str(order_id).strip():
            raise ValueError('Broker order has no identity')
        for field, expected in (('client_order_id', row['client_id']), ('symbol', row['symbol']), ('side', row['side'])):
            actual = value(order, field)
            if actual is not None and str(actual) != expected:
                raise ValueError(f'Broker order {field} mismatch')
        if row['order_id'] and str(order_id) != row['order_id']:
            raise ValueError('Broker order ID mismatch')

    def reconcile_one(self, client_id, order):
        row = self.db.execute("SELECT * FROM order_intents WHERE client_id=?", (client_id,)).fetchone()
        if row is None or row['status'] != 'pending':
            return
        self._validate_identity(row, order)
        status = str(value(order, 'status'))
        if status not in TERMINAL:
            return
        qty = float(value(order, 'filled_qty', 0) or 0)
        price = float(value(order, 'filled_avg_price', 0) or 0)
        if not math.isfinite(qty) or qty < 0 or (qty > 0 and (not math.isfinite(price) or price <= 0)):
            raise ValueError('Invalid broker fill')
        if status == 'filled' and qty <= 0:
            raise ValueError('Filled order has no filled quantity')
        if row['quantity'] is not None and qty > float(row['quantity']) + 1e-8:
            raise ValueError('Broker filled quantity exceeds request')
        if qty > 0 and row['extended_hours']:
            limit = float(row['limit_price'])
            if (row['side'] == 'buy' and price > limit + 1e-8) or (row['side'] == 'sell' and price < limit - 1e-8):
                raise ValueError('Broker fill violates extended-hours limit')
        now = datetime.now(timezone.utc)
        completed = value(order, 'filled_at') or value(order, 'updated_at')
        if completed is None:
            if qty > 0:
                raise ValueError('Broker fill has no timestamp')
            completed = now
        if isinstance(completed, str):
            completed = datetime.fromisoformat(completed.replace('Z', '+00:00'))
        if not isinstance(completed, datetime) or completed.tzinfo is None or completed.utcoffset() is None:
            raise ValueError('Broker timestamp must include timezone')
        completed = completed.astimezone(timezone.utc)
        if completed > now + timedelta(minutes=1) or completed < datetime.fromisoformat(row['created_at']) - timedelta(seconds=5):
            raise ValueError('Broker timestamp is outside intent lifetime')
        completed = completed.isoformat()
        reference_price = float(row['reference_price']) if row['reference_price'] is not None else None
        slippage_bps = None
        if qty > 0 and reference_price is not None:
            if not math.isfinite(reference_price) or reference_price <= 0:
                raise ValueError('Invalid reference price')
            if row['side'] == 'buy':
                slippage_bps = (price - reference_price) / reference_price * 10000
            else:
                slippage_bps = (reference_price - price) / reference_price * 10000
        realized_pnl = None
        with self.db:
            if qty > 0:
                if row['side'] == 'buy':
                    self.db.execute('''INSERT INTO paper_trades
                        (symbol,score,order_id,status,quantity,entry_price,opened_at,fill_verified,
                         entry_slippage_bps,entry_reason)
                        VALUES (?,?,?,'OPEN',?,?,?,1,?,?)''',
                        (row['symbol'], row['score'], str(order.id), qty, price, completed,
                         slippage_bps, row['rationale']))
                else:
                    entry = float(row['entry_price'])
                    if not math.isfinite(entry) or entry <= 0:
                        raise ValueError('Invalid broker entry basis')
                    trades = self.db.execute("SELECT * FROM paper_trades WHERE symbol=? AND status='OPEN' AND fill_verified=1 ORDER BY id",
                                             (row['symbol'],)).fetchall()
                    trade = trades[0] if trades else None
                    # Each terminal sell records its actual executed quantity. Partial
                    # cancellation leaves the unsold position open for the next exit.
                    to_consume = qty
                    for lot in trades:
                        consumed = min(float(lot['quantity']), to_consume)
                        remaining = float(lot['quantity']) - consumed
                        self.db.execute("UPDATE paper_trades SET quantity=?, status=? WHERE id=?",
                                        (remaining, 'OPEN' if remaining > 1e-8 else 'CONSUMED', lot['id']))
                        to_consume -= consumed
                        if to_consume <= 1e-8:
                            break
                    realized_pnl = (price-entry)*qty
                    self.db.execute('''INSERT INTO paper_trades
                        (symbol,score,order_id,status,quantity,entry_price,exit_price,realized_pnl,
                         opened_at,closed_at,fill_verified,entry_slippage_bps,exit_slippage_bps,
                         entry_reason,exit_reason)
                        VALUES (?,?,?,'CLOSED',?,?,?,?,?,?,1,?,?,?,?)''',
                        (row['symbol'], trade['score'] if trade else 0, str(order.id), qty,
                         entry, price, realized_pnl,
                         trade['opened_at'] if trade else row['created_at'], completed,
                         trade['entry_slippage_bps'] if trade else None, slippage_bps,
                         trade['entry_reason'] if trade else None, row['rationale']))
            self.db.execute('''UPDATE order_intents SET status=?, order_id=?, filled_qty=?,
                            filled_price=?, slippage_bps=?, completed_at=? WHERE client_id=?''',
                            (status, str(order.id), qty, price or None, slippage_bps, completed, client_id))
        if qty > 0:
            slip = f" slippage={slippage_bps:.2f}bps" if slippage_bps is not None else ""
            if row['side'] == 'buy':
                print(f"[FILL VERIFIED] BUY {row['symbol']} qty={qty:.9f} price={price:.4f}{slip} broker_status={status}")
            else:
                print(f"[FILL VERIFIED] SELL {row['symbol']} qty={qty:.9f} price={price:.4f}{slip} realized_pnl=${realized_pnl:.4f} broker_status={status}")

    def entry_block(self, symbol, now=None, cooldown_minutes=30, daily_entries=6, trade_day_start=None):
        now = now or datetime.now(timezone.utc)
        from zoneinfo import ZoneInfo
        local = now.astimezone(ZoneInfo('America/New_York'))
        start = local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).isoformat()
        if trade_day_start is not None:
            start = trade_day_start.astimezone(timezone.utc).isoformat()
        count = self.db.execute("SELECT COUNT(*) FROM order_intents WHERE side='buy' AND created_at>=?", (start,)).fetchone()[0]
        if count >= daily_entries:
            return 'daily entry attempt cap reached'
        if self.db.execute(
                "SELECT 1 FROM paper_trades WHERE symbol=? AND status='CLOSED' "
                "AND fill_verified=1 AND realized_pnl < 0 AND closed_at>=? LIMIT 1",
                (symbol, start)).fetchone():
            return 'symbol locked after a realized loss today'
        cutoff = (now-timedelta(minutes=cooldown_minutes)).isoformat()
        if self.db.execute("SELECT 1 FROM order_intents WHERE symbol=? AND (status='pending' OR created_at>=? OR completed_at>=?) LIMIT 1",
                           (symbol, cutoff, cutoff)).fetchone():
            return 'symbol cooldown or unresolved order'
        return None


    def cancel_stale_extended(self, now=None, max_age_seconds=120):
        """Cancel only our aged extended limit intents; never assume cancellation/fill."""
        now = now or datetime.now(timezone.utc)
        for row in self.pending():
            if not row['extended_hours'] or not row['order_id']:
                continue
            if (now - datetime.fromisoformat(row['created_at'])).total_seconds() < max_age_seconds:
                continue
            try:
                self.trading.cancel_order_by_id(row['order_id'])
                print(f"[EXTENDED CANCEL REQUEST] {row['symbol']} expired quote/intent; awaiting broker reconciliation")
            except Exception as exc:
                print(f"[EXTENDED CANCEL] {row['symbol']} unresolved: {type(exc).__name__}")
