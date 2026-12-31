import os
import time
import math
from dataclasses import replace
from decimal import Decimal, ROUND_DOWN, ROUND_UP
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from strategy import score_signal
from execution import PaperExecution, terminal_without_fill
from paper_order_audit import PaperOrderAudit
from guardian_agent import GuardianAgent
from market_data_agent import MarketDataAgent
from dashboard_feed import start_dashboard_feed
from dashboard_runtime import publish_runtime
from scout import MarketScout
from journal import PerformanceAnalyzer, TradeJournal
from performance_agent import PerformanceAgent
from exit_agent import ExitAgent
from risk_agent import RiskAgent
from after_hours_agent import AfterHoursLearningAgent, ResearchCandidate
from paper_tuning import resolve_paper_sizing
from trade_gate import assess_market_regime, build_technical_plan
from research_gate import ResearchGate
from decision_intelligence import DecisionIntelligenceAgent
from intraday_intelligence import IntradayContextAgent
from quote_intelligence import LevelOneQuoteAgent, entry_quote_rejection, prefilter_entry_quotes
from market_sessions import ET, ExtendedSessionCalendar, asset_eligible, day_start
from universe import DEFAULT_UNIVERSE, liquid_watchlist
from advanced_system import (
    AdvancedDecisionEngine,
    AdvancedFeatureStore,
    ChampionChallengerLab,
    MarketRegimeClassifier,
    PortfolioRiskModel,
    AdvancedOpportunityRouter,
    build_feature_vector,
    strategy_quality_decision,
)


# ---------------------------
# PAPER-TRADING SAFETY GUARDS
# ---------------------------
PAPER_ONLY = os.getenv("PAPER_ONLY", "true").lower() == "true"
if not PAPER_ONLY:
    raise RuntimeError("This starter agent is locked to paper trading. Set PAPER_ONLY=true.")

API_KEY = os.environ["APCA_API_KEY_ID"]
SECRET_KEY = os.environ["APCA_API_SECRET_KEY"]

# Trading configuration
SYMBOLS = [s.strip().upper() for s in os.getenv(
    "SYMBOLS", ",".join(DEFAULT_UNIVERSE)
).split(",") if s.strip()]
EXTENDED_HOURS_ENABLED = os.getenv("EXTENDED_HOURS_ENABLED", "true").lower() == "true"
RESEARCH_CORE = ("AMD", "TSM", "TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AVGO", "JPM", "BAC", "XOM", "CVX", "LLY", "UNH", "CAT", "GE", "WMT", "COST")
MARKET_BENCHMARKS = tuple(s.strip().upper() for s in os.getenv("MARKET_BENCHMARKS", "SPY,QQQ").split(",") if s.strip())
LOOKBACK_MINUTES = int(os.getenv("LOOKBACK_MINUTES", "30"))
ENTRY_DIP_PCT = float(os.getenv("ENTRY_DIP_PCT", "0.35")) / 100.0
TAKE_PROFIT_PCT = float(os.getenv("TAKE_PROFIT_PCT", "0.45")) / 100.0
STOP_LOSS_PCT = float(os.getenv("STOP_LOSS_PCT", "0.50")) / 100.0
PAPER_BANKROLL = float(os.getenv("PAPER_BANKROLL", "500"))
MAX_TRADE_NOTIONAL = float(os.getenv("MAX_TRADE_NOTIONAL", "25"))
DAILY_PROFIT_TARGET = float(os.getenv("DAILY_PROFIT_TARGET", "10"))
DAILY_LOSS_LIMIT = float(os.getenv("DAILY_LOSS_LIMIT", "10"))
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "60"))
MIN_SIGNAL_SCORE = int(os.getenv("MIN_SIGNAL_SCORE", "60"))
MIN_RELATIVE_VOLUME = float(os.getenv("MIN_RELATIVE_VOLUME", "1.0"))
MIN_REWARD_RISK = float(os.getenv("MIN_REWARD_RISK", "1.0"))
MAX_ATR_PCT = float(os.getenv("MAX_ATR_PCT", "2.0")) / 100.0
RESEARCH_GATE_ENABLED = os.getenv("RESEARCH_GATE_ENABLED", "true").lower() == "true"
NEWS_LOOKBACK_MINUTES = int(os.getenv("NEWS_LOOKBACK_MINUTES", "120"))
RESEARCH_CACHE_SECONDS = int(os.getenv("RESEARCH_CACHE_SECONDS", "300"))
INTELLIGENCE_GATE_ENABLED = os.getenv("INTELLIGENCE_GATE_ENABLED", "true").lower() == "true"
INTELLIGENCE_CACHE_SECONDS = int(os.getenv("INTELLIGENCE_CACHE_SECONDS", "900"))
SCREEN_MAX_PE = float(os.getenv("SCREEN_MAX_PE", "20"))
SCREEN_MIN_REVENUE_GROWTH_PCT = float(os.getenv("SCREEN_MIN_REVENUE_GROWTH_PCT", "8"))
FUNDAMENTAL_GATE_STRICT = os.getenv("FUNDAMENTAL_GATE_STRICT", "false").lower() == "true"
MAX_DAILY_CHASE_PCT = float(os.getenv("MAX_DAILY_CHASE_PCT", "2.5")) / 100.0
INTRADAY_CONTEXT_ENABLED = os.getenv("INTRADAY_CONTEXT_ENABLED", "true").lower() == "true"
INTRADAY_CONTEXT_CACHE_SECONDS = int(os.getenv("INTRADAY_CONTEXT_CACHE_SECONDS", "180"))
MAX_RISK_PER_TRADE_PCT = float(os.getenv("MAX_RISK_PER_TRADE_PCT", "1.0")) / 100.0
LEVEL1_QUOTES_ENABLED = os.getenv("LEVEL1_QUOTES_ENABLED", "true").lower() == "true"
MAX_QUOTE_AGE_SECONDS = int(os.getenv("MAX_QUOTE_AGE_SECONDS", "120"))
MAX_SPREAD_BPS = float(os.getenv("MAX_SPREAD_BPS", "30"))
MAX_QUOTE_DISLOCATION_PCT = float(os.getenv("MAX_QUOTE_DISLOCATION_PCT", "1.0")) / 100.0
ADVANCED_SYSTEM_ENABLED = os.getenv("ADVANCED_SYSTEM_ENABLED", "true").lower() == "true"
ADVANCED_MIN_STRATEGY_SCORE = float(os.getenv("ADVANCED_MIN_STRATEGY_SCORE", "60"))
ADVANCED_MIN_PROBABILITY = float(os.getenv("ADVANCED_MIN_PROBABILITY", "0.50"))
ADVANCED_MIN_EV_PCT = float(os.getenv("ADVANCED_MIN_EV_PCT", "0.0"))
PORTFOLIO_MAX_SECTOR_POSITIONS = int(os.getenv("PORTFOLIO_MAX_SECTOR_POSITIONS", "2"))
PORTFOLIO_MAX_CORRELATION = float(os.getenv("PORTFOLIO_MAX_CORRELATION", "0.90"))
CHALLENGER_MIN_SAMPLE = int(os.getenv("CHALLENGER_MIN_SAMPLE", "30"))
SCOUT_TOP_N = int(os.getenv("SCOUT_TOP_N", "3"))
PERFORMANCE_DAYS = int(os.getenv("PERFORMANCE_DAYS", "7"))
PERFORMANCE_MIN_TRADES = int(os.getenv("PERFORMANCE_MIN_TRADES", "10"))
TRAILING_ARM_PCT = float(os.getenv("TRAILING_ARM_PCT", "0.35")) / 100.0
TRAILING_GAP_PCT = float(os.getenv("TRAILING_GAP_PCT", "0.20")) / 100.0
MAX_TOTAL_EXPOSURE = float(os.getenv("MAX_TOTAL_EXPOSURE", "75"))
MAX_OPEN_POSITIONS = int(os.getenv("MAX_OPEN_POSITIONS", "3"))
PAPER_TUNING_PROFILE = os.getenv("PAPER_TUNING_PROFILE", "baseline").strip().lower()
_sizing = resolve_paper_sizing(
    PAPER_TUNING_PROFILE,
    max_trade_notional=MAX_TRADE_NOTIONAL,
    max_total_exposure=MAX_TOTAL_EXPOSURE,
    max_open_positions=MAX_OPEN_POSITIONS,
)
MAX_TRADE_NOTIONAL = _sizing.max_trade_notional
MAX_TOTAL_EXPOSURE = _sizing.max_total_exposure
MAX_OPEN_POSITIONS = _sizing.max_open_positions
ENTRY_COOLDOWN_MINUTES = int(os.getenv("ENTRY_COOLDOWN_MINUTES", "30"))
MAX_DAILY_ENTRIES = int(os.getenv("MAX_DAILY_ENTRIES", "6"))
MAX_BAR_AGE_SECONDS = int(os.getenv("MAX_BAR_AGE_SECONDS", "180"))
AFTER_HOURS_LOOKBACK_DAYS = int(os.getenv("AFTER_HOURS_LOOKBACK_DAYS", "180"))
AFTER_HOURS_MIN_TEST_TRADES = int(os.getenv("AFTER_HOURS_MIN_TEST_TRADES", "3"))

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)
data = StockHistoricalDataClient(API_KEY, SECRET_KEY)
journal = TradeJournal()
execution = PaperExecution(trading, journal)
session_calendar = ExtendedSessionCalendar(trading)
guardian = GuardianAgent(journal.connection)
market_data_agent = MarketDataAgent(data, lookback=LOOKBACK_MINUTES, max_age_seconds=MAX_BAR_AGE_SECONDS)
scout = MarketScout(ENTRY_DIP_PCT, MIN_SIGNAL_SCORE, SCOUT_TOP_N)
performance_agent = PerformanceAgent(journal, PERFORMANCE_MIN_TRADES)
exit_agent = ExitAgent(TAKE_PROFIT_PCT, STOP_LOSS_PCT,
                       TRAILING_ARM_PCT, TRAILING_GAP_PCT, connection=journal.connection)
risk_agent = RiskAgent(
    minimum_score=MIN_SIGNAL_SCORE,
    max_trade_notional=MAX_TRADE_NOTIONAL,
    max_total_exposure=MAX_TOTAL_EXPOSURE,
    max_open_positions=MAX_OPEN_POSITIONS,
    daily_profit_target=DAILY_PROFIT_TARGET,
    daily_loss_limit=DAILY_LOSS_LIMIT,
    paper_bankroll=PAPER_BANKROLL,
    max_risk_per_trade_pct=MAX_RISK_PER_TRADE_PCT,
)
after_hours_agent = AfterHoursLearningAgent(
    minimum_test_trades=AFTER_HOURS_MIN_TEST_TRADES,
)
research_gate = ResearchGate(
    API_KEY,
    SECRET_KEY,
    news_lookback_minutes=NEWS_LOOKBACK_MINUTES,
    cache_seconds=RESEARCH_CACHE_SECONDS,
)
decision_intelligence = DecisionIntelligenceAgent(
    data,
    cache_seconds=INTELLIGENCE_CACHE_SECONDS,
    max_pe=SCREEN_MAX_PE,
    min_revenue_growth_pct=SCREEN_MIN_REVENUE_GROWTH_PCT,
    strict_value_screen=FUNDAMENTAL_GATE_STRICT,
    max_chase_pct=MAX_DAILY_CHASE_PCT,
)
intraday_context = IntradayContextAgent(data, cache_seconds=INTRADAY_CONTEXT_CACHE_SECONDS, max_age_seconds=MAX_BAR_AGE_SECONDS)
quote_agent = LevelOneQuoteAgent(data, max_age_seconds=MAX_QUOTE_AGE_SECONDS)
advanced_store = AdvancedFeatureStore(journal.connection)
advanced_regime_classifier = MarketRegimeClassifier()
advanced_router = AdvancedOpportunityRouter(
    minimum_signal_score=MIN_SIGNAL_SCORE,
    minimum_strategy_score=ADVANCED_MIN_STRATEGY_SCORE,
    top_n=SCOUT_TOP_N,
    calibration_store=advanced_store,
    verified_calibration=True,
)
advanced_portfolio = PortfolioRiskModel(
    max_sector_positions=PORTFOLIO_MAX_SECTOR_POSITIONS,
    max_pair_correlation=PORTFOLIO_MAX_CORRELATION,
)
advanced_engine = AdvancedDecisionEngine(
    advanced_store,
    take_profit_pct=TAKE_PROFIT_PCT,
    stop_loss_pct=STOP_LOSS_PCT,
    minimum_strategy_score=ADVANCED_MIN_STRATEGY_SCORE,
    minimum_probability=ADVANCED_MIN_PROBABILITY,
    minimum_expected_value_pct=ADVANCED_MIN_EV_PCT,
    verified_calibration=True,
)
research_lab = ChampionChallengerLab(
    advanced_store,
    minimum_sample=CHALLENGER_MIN_SAMPLE,
    verified_only=True,
)
_clock_degraded = False
_verified_open_until = None
_last_challenger_day = None
_last_challenger_attempt = None


def market_is_open():
    global _clock_degraded, _verified_open_until
    try:
        clock = trading.get_clock()
        publish_runtime(journal.path, market=dict(is_open=bool(clock.is_open),
                        next_open=clock.next_open.isoformat(), next_close=clock.next_close.isoformat(),
                        observed_at=datetime.now(timezone.utc).isoformat()))
        _clock_degraded = False
        guardian.record_success('clock')
        now = datetime.now(timezone.utc)
        _verified_open_until = (min(clock.next_close, now + timedelta(seconds=90))
                                if clock.is_open else None)
        if not clock.is_open:
            print(f"[status] Market closed. next_open={clock.next_open}")
        return bool(clock.is_open)
    except Exception as exc:
        _clock_degraded = True
        guardian.record_failure('clock')
        now = datetime.now(timezone.utc)
        if _verified_open_until is not None and now < _verified_open_until:
            print('[CLOCK] using recently verified session for exits only')
            return True
        # Never submit queued overnight orders or start research on unknown state.
        print('[CLOCK] session unverified; orders and research paused')
        return None


def account_equity():
    acct = trading.get_account()
    publish_runtime(journal.path, account=dict(equity=float(acct.equity),
                    last_equity=float(acct.last_equity),
                    observed_at=datetime.now(timezone.utc).isoformat()))
    return float(acct.equity)


def account_daily_pnl():
    acct = trading.get_account()
    publish_runtime(journal.path, account=dict(equity=float(acct.equity),
                    last_equity=float(acct.last_equity),
                    observed_at=datetime.now(timezone.utc).isoformat()))
    return float(acct.equity) - float(acct.last_equity)


def positions():
    current = {p.symbol: p for p in trading.get_all_positions()}
    publish_runtime(journal.path, positions=[dict(symbol=p.symbol,quantity=float(p.qty),
                    entry_price=float(p.avg_entry_price),market_value=float(p.market_value),
                    unrealized_pnl=float(p.unrealized_pl)) for p in current.values()],
                    positions_observed_at=datetime.now(timezone.utc).isoformat())
    return current


def open_orders():
    req = GetOrdersRequest(status=QueryOrderStatus.OPEN)
    return trading.get_orders(filter=req)


def has_open_order(symbol):
    return any(o.symbol == symbol for o in open_orders())


def recent_bars(symbol, minimum_bars=None):
    """Compatibility helper; the trading loop uses one watchlist-wide request."""
    result = market_data_agent.fetch([symbol], held_symbols=[symbol] if minimum_bars == 2 else [],
                                     now=datetime.now(timezone.utc))
    return result.bars.get(symbol)


def historical_hour_bars(symbol):
    """Fetch closed-market research data; this function never places orders."""
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=AFTER_HOURS_LOOKBACK_DAYS)
    req = StockBarsRequest(
        symbol_or_symbols=[symbol], timeframe=TimeFrame.Hour,
        start=start, end=end, feed=DataFeed.IEX,
    )
    bars = data.get_stock_bars(req).df
    if bars.empty:
        return None
    if isinstance(bars.index, pd.MultiIndex):
        try:
            bars = bars.xs(symbol)
        except Exception:
            return None
    return bars


def run_challenger_lab_once(now=None):
    """Evaluate existing verified opportunities once per Eastern date.

    Extended mode can be active even when its data is unusable. Do not wait
    for a completely closed session to run the lightweight, shadow-only lab.
    Never change trading rules or submit orders; throttle failed attempts.
    """
    global _last_challenger_day, _last_challenger_attempt
    now = now or datetime.now(timezone.utc)
    if not ADVANCED_SYSTEM_ENABLED or _clock_degraded:
        return False
    day = now.astimezone(ET).date()
    if _last_challenger_day == day:
        return False
    if _last_challenger_attempt is not None and (now - _last_challenger_attempt).total_seconds() < 900:
        return False
    _last_challenger_attempt = now
    try:
        report = research_lab.run(now=now)
        ChampionChallengerLab.log_summary(report)
    except Exception as exc:
        print(f'[RESEARCH LAB] shadow evaluation unavailable: {type(exc).__name__}; retry after 15m')
        return False
    _last_challenger_day = day
    return True


def run_after_hours_learning():
    print("[AFTER HOURS] Market closed; starting knowledge-only historical research.")
    run_challenger_lab_once()
    bars_by_symbol = {}
    # Keep the heavyweight historical run bounded; the live scanner ranks the expanded universe.
    pool = SYMBOLS or list(RESEARCH_CORE)
    offset = (datetime.now(timezone.utc).date().toordinal() * 20) % len(pool)
    research_symbols = (pool[offset:] + pool[:offset])[:20]
    print(f'[CLOSED RESEARCH] rotating {len(research_symbols)} of {len(pool)} symbols')
    for symbol in research_symbols:
        try:
            bars = historical_hour_bars(symbol)
            if bars is not None and not bars.empty:
                bars_by_symbol[symbol] = bars
        except Exception as exc:
            print(f'[RESEARCH DATA] {symbol}: {type(exc).__name__}; other symbols continue')
    current = ResearchCandidate(
        dip_threshold=ENTRY_DIP_PCT,
        minimum_score=MIN_SIGNAL_SCORE,
        take_profit=TAKE_PROFIT_PCT,
        stop_loss=STOP_LOSS_PCT,
    )
    report = after_hours_agent.run(bars_by_symbol, current)
    AfterHoursLearningAgent.log_summary(report)


def extended_limit_price(quote, side):
    # Do not exceed the observed ask or undercut the bid; sub-penny prices use four decimals.
    value = Decimal(str(quote.ask if side == 'buy' else quote.bid))
    step = Decimal('0.01') if value >= 1 else Decimal('0.0001')
    return float(value.quantize(step, rounding=ROUND_DOWN if side == 'buy' else ROUND_UP))


def extended_quote_valid(quote, session, *, entry=True):
    if quote is None or not quote.available or not session.contains(quote.timestamp):
        return False
    now = datetime.now(timezone.utc)
    if not session.contains(now) or not 0 <= (now - quote.timestamp).total_seconds() <= min(MAX_QUOTE_AGE_SECONDS, 60):
        return False
    if quote.feed not in ({'boats'} if session.name == 'overnight' else {'sip', 'iex'}):
        return False
    if entry and (quote.spread_bps is None or quote.spread_bps > MAX_SPREAD_BPS or (session.end - now).total_seconds() < 120):
        return False
    return True


def extended_asset_ok(symbol, session):
    try:
        # Raw response retains overnight_tradable/halted fields absent on older SDK models.
        return asset_eligible(trading.get(f'/assets/{symbol}'), session)
    except Exception as exc:
        print(f'[EXTENDED ASSET] {symbol}: eligibility unavailable {type(exc).__name__}')
        return False


def extended_quote_agent(session):
    return (LevelOneQuoteAgent(data, max_age_seconds=min(MAX_QUOTE_AGE_SECONDS, 60),
                               feed=DataFeed.BOATS, fallback_feed=None)
            if session.name == 'overnight' else quote_agent)


def submit_buy(symbol, price, notional, score=0, rationale=None, reference_price=None, *, session=None, quote=None):
    notional = float(notional)
    if not math.isfinite(notional) or not 1 <= notional <= MAX_TRADE_NOTIONAL:
        raise ValueError('Buy notional is outside configured limits')
    if session is not None:
        if notional > 5.0:
            raise ValueError('extended paper entry exceeds $5 cap')
        if not extended_quote_valid(quote, session) or not extended_asset_ok(symbol, session):
            raise ValueError('extended entry eligibility or executable quote not verified')
        limit = extended_limit_price(quote, 'buy')
        qty = float((Decimal(str(notional)) / Decimal(str(limit))).quantize(Decimal('0.000000001'), rounding=ROUND_DOWN))
        if qty <= 0:
            raise ValueError('extended fractional quantity below minimum')
        order = execution.submit(symbol, 'buy', score=score, quantity=qty, limit_price=limit,
                                 extended_hours=True, reference_price=quote.ask, rationale=f'{session.name}; {rationale or ""}')
    else:
        order = execution.submit(symbol, 'buy', score=score, notional=round(notional, 2),
                                 reference_price=reference_price or price, rationale=rationale)
    label = "PAPER BUY REJECTED" if terminal_without_fill(order) else "PAPER BUY SUBMITTED"
    print(f"[{label}] {symbol} ${notional:.2f} order={order.id}")
    return order, notional


def submit_sell(symbol, qty, reason, entry_price, reference_price=None, *, session=None, quote=None):
    qty = float(qty)
    if not math.isfinite(qty) or qty <= 0:
        raise ValueError('Sell quantity must be finite and positive')
    if session is not None:
        if not extended_quote_valid(quote, session, entry=False) or not extended_asset_ok(symbol, session):
            raise ValueError('extended exit eligibility or executable quote not verified')
        order = execution.submit(symbol, 'sell', quantity=qty, entry_price=entry_price,
                                 limit_price=extended_limit_price(quote, 'sell'), extended_hours=True,
                                 reference_price=quote.bid, rationale=f'{session.name}; {reason}')
    else:
        order = execution.submit(symbol, 'sell', quantity=qty, entry_price=entry_price,
                                 reference_price=reference_price, rationale=reason)
    label = "PAPER SELL REJECTED" if terminal_without_fill(order) else "PAPER SELL SUBMITTED"
    print(f"[{label}] {symbol} qty={qty} reason={reason} order={order.id}")
    return order


def bar_data(bars):
    row = bars.iloc[-1]
    return {name: float(value) for name, value in row.items() if name in {"open", "high", "low", "close", "volume", "trade_count", "vwap"}}


def daily_summary():
    report = PerformanceAnalyzer(journal).report(1)
    print(
        f"[PAPER DAILY] signals={report['signals']} accepted={report['accepted_signals']} "
        f"rejected={report['rejected_signals']} trades={report['paper_trades']} "
        f"wins={report['wins']} losses={report['losses']} "
        f"P/L=${report['total_profit_loss']:.2f} drawdown=${report['maximum_drawdown']:.2f} "
        f"entry_slip={report['average_entry_slippage_bps']:.2f}bps "
        f"exit_slip={report['average_exit_slippage_bps']:.2f}bps"
    )
    PerformanceAgent.log_summary(performance_agent.analyze(PERFORMANCE_DAYS))


def manage_positions(pos, bars_by_symbol, orders, *, session=None):
    pending_symbols = {row['symbol'] for row in execution.pending()}
    healthy = True
    exit_quotes = extended_quote_agent(session).fetch(list(pos)) if session is not None and pos else {}
    for symbol, position in pos.items():
        try:
            bars = bars_by_symbol.get(symbol)
            if bars is None:
                healthy = False
                print(f"[EXIT DATA] {symbol}: no fresh completed bars; exit decision unavailable")
                continue
            if symbol in pending_symbols or any(o.symbol == symbol for o in orders):
                continue
            entry, qty = float(position.avg_entry_price), float(position.qty)
            if not math.isfinite(entry) or entry <= 0 or not math.isfinite(qty) or qty <= 0:
                healthy = False
                print(f"[EXIT] {symbol}: invalid or unsupported position requires review")
                continue
            tracked = journal.connection.execute(
                "SELECT order_id FROM paper_trades WHERE symbol=? AND status='OPEN' AND fill_verified=1 ORDER BY id DESC LIMIT 1",
                (symbol,)).fetchone()
            identity = tracked['order_id'] if tracked else 'broker-existing'
            decision = exit_agent.decide(symbol, entry, bars, entry_identity=identity)
            if decision.action == 'SELL':
                order = submit_sell(symbol, qty, decision.reason, entry,
                                    reference_price=float(bars['close'].iloc[-1]),
                                    **({"session": session, "quote": exit_quotes.get(symbol)} if session else {}))
                rejected = terminal_without_fill(order)
                if rejected:
                    healthy = False
                journal.record_cycle(symbol=symbol, current_price=float(bars['close'].iloc[-1]),
                                     market_data=bar_data(bars), decision='REJECT' if rejected else 'SELL', order=order,
                                     rejection_reason='broker terminal exit without fill' if rejected else None)
            else:
                price = float(bars['close'].iloc[-1])
                journal.record_cycle(symbol=symbol, current_price=price, market_data=bar_data(bars),
                                     signal=score_signal(bars, ENTRY_DIP_PCT), decision='HOLD',
                                     quantity=qty, entry_price=entry, unrealized_pnl=(price-entry)*qty)
        except Exception as exc:
            healthy = False
            print(f"[EXIT] {symbol}: {type(exc).__name__}: {exc}")
    if healthy:
        guardian.record_success('exit_management')
    else:
        guardian.record_failure('exit_management')
    return healthy


def run_cycle():
    # Reconcile even while closed, so late fills and cancellations are recorded.
    reconciled = execution.reconcile()
    if reconciled:
        guardian.record_success('reconciliation')
    else:
        guardian.record_failure('reconciliation')
    if EXTENDED_HOURS_ENABLED:
        execution.cancel_stale_extended()
    market_state = market_is_open()
    session = None
    if market_state is False and EXTENDED_HOURS_ENABLED and not _clock_degraded:
        try:
            session = session_calendar.resolve(datetime.now(timezone.utc))
        except Exception as exc:
            print(f'[SESSION] extended calendar unavailable: {type(exc).__name__}; orders paused')
            return False
    if market_state is not True and session is None:
        return market_state
    if session is not None:
        print(f'[EXTENDED SESSION] {session.name} trade_date={session.trade_date} paper-only')
        publish_runtime(journal.path, market=dict(is_open=True, regular_open=False, session=session.name,
                        next_close=session.end.isoformat(), observed_at=datetime.now(timezone.utc).isoformat()))
    pos = positions()
    orders = open_orders()
    scan_symbols = [*pos, *SYMBOLS, *MARKET_BENCHMARKS]
    feed, feed_reason = market_data_agent.select_feed(MARKET_BENCHMARKS, session=session)
    snapshot = market_data_agent.fetch_for_cycle(scan_symbols, benchmarks=MARKET_BENCHMARKS,
                       held_symbols=pos, session=session, feed=feed)
    if feed == DataFeed.SIP and not snapshot.bars:
        feed, feed_reason = market_data_agent.record_feed_failure(session=session)
        snapshot = market_data_agent.fetch_for_cycle(scan_symbols, benchmarks=MARKET_BENCHMARKS,
                           held_symbols=pos, session=session, feed=feed)
    if snapshot.skipped:
        print(f'[EXTENDED DATA] benchmark probe incomplete; skipped {len(snapshot.skipped)} non-held symbols')
    if session is not None and session.name == 'overnight' and not snapshot.bars:
        # Indicative prices are for research only.
        indicative = LevelOneQuoteAgent(data, feed=DataFeed.OVERNIGHT, fallback_feed=None)
        observed = indicative.fetch(RESEARCH_CORE)
        print(f'[OVERNIGHT RESEARCH] indicative_quotes={sum(q.available for q in observed.values())}/{len(observed)}; verified BOATS bars unavailable; orders paused')
    print(f'[MARKET FEED] feed={feed.value} reason={feed_reason}')
    # Single source of truth per cycle; no mixing consolidated and IEX data.
    cycle_quote_agent = LevelOneQuoteAgent(data, max_age_seconds=MAX_QUOTE_AGE_SECONDS,
                                         feed=feed, fallback_feed=None)
    eligible_symbols = liquid_watchlist(snapshot.bars, SYMBOLS, maximum=40)
    print(f'[UNIVERSE] scanned={len(set(SYMBOLS))} liquid_candidates={len(eligible_symbols)}')
    bars_by_symbol = snapshot.bars
    advanced_regime = advanced_regime_classifier.classify(
        bars_by_symbol, MARKET_BENCHMARKS
    )
    if feed == DataFeed.SIP:
        advanced_regime = replace(advanced_regime, name=advanced_regime.name + ":sip")
    if session is not None:
        advanced_regime = replace(advanced_regime, name=session.prefix + advanced_regime.name)
    if ADVANCED_SYSTEM_ENABLED:
        current_prices = {
            symbol: float(bars["close"].iloc[-1])
            for symbol, bars in bars_by_symbol.items()
            if bars is not None and not bars.empty
        }
        price_times = {
            symbol: bars.index[-1].to_pydatetime() + timedelta(minutes=1)
            for symbol, bars in bars_by_symbol.items()
            if symbol in current_prices and isinstance(bars.index, pd.DatetimeIndex)
            and bars.index.tz is not None
        }
        resolved_updates = advanced_store.update_counterfactuals(current_prices, price_times=price_times, session=session, regular_only=session is None, price_feed=feed.value)
        print(
            f"[ADVANCED REGIME] {advanced_regime.name} trend={advanced_regime.trend} "
            f"vol={advanced_regime.volatility} breadth={advanced_regime.breadth:.2f} "
            f"counterfactual_updates={resolved_updates}"
        )
    if snapshot.transport_ok:
        guardian.record_success('market_data')
    else:
        # Unentitled extended data is not a regular-session infrastructure outage.
        if session is None:
            guardian.record_failure('market_data')
        else:
            print('[EXTENDED DATA] transport unavailable; no entries authorized')
    print(f'[DATA AGENT] ready={len(snapshot.bars)} rejected={len(snapshot.rejected)} '
          f'requests={snapshot.request_count} elapsed={snapshot.elapsed_seconds:.3f}s')
    for symbol, reason in snapshot.rejected.items():
        if symbol in pos or symbol in MARKET_BENCHMARKS:
            print(f'[DATA QUALITY] {symbol}: {reason}')
    if session is not None and snapshot.rejected:
        print(f'[EXTENDED DATA] rejected={len(snapshot.rejected)} of {len(set(scan_symbols))-len(snapshot.skipped)} probed; skipped={len(snapshot.skipped)}; no stale data used')
    # Daily limits and entry failures must never bypass position protection.
    exits_healthy = manage_positions(pos, bars_by_symbol, orders, **({"session": session} if session else {}))
    if _clock_degraded or not guardian.entry_allowed() or not exits_healthy:
        print('[GUARDIAN] entries paused; exit management remains active')
        return True
    pnl = account_daily_pnl()
    if session is not None and (not ADVANCED_SYSTEM_ENABLED or not snapshot.transport_ok or not all(s in bars_by_symbol for s in MARKET_BENCHMARKS)):
        print("[EXTENDED GUARD] advanced evidence and fresh complete benchmark data required")
        # No new risk is permitted; use the regular-close data for the small
        # shadow-only calibration summary instead of starving research on 24/5.
        if session.name == 'after_hours' and reconciled and not pos and not orders and not execution.pending():
            run_challenger_lab_once()
        return True
    if not reconciled or execution.pending():
        print('[ENTRY GUARD] unresolved orders; entries paused')
        return True
    if pnl >= DAILY_PROFIT_TARGET or pnl <= -DAILY_LOSS_LIMIT:
        print(f'[ENTRY GUARD] daily limit reached: ${pnl:.2f}; exits remain active')
        return True
    if not math.isfinite(pnl):
        print('[ENTRY GUARD] invalid daily P/L')
        return True
    if EXTENDED_HOURS_ENABLED:
        cycle_start = day_start(datetime.now(timezone.utc)).isoformat()
        realized_today = journal.connection.execute(
            "SELECT COALESCE(SUM(realized_pnl),0) FROM paper_trades WHERE status='CLOSED' AND fill_verified=1 AND closed_at>=?",
            (cycle_start,)).fetchone()[0]
        if not math.isfinite(float(realized_today)) or realized_today <= -DAILY_LOSS_LIMIT or realized_today >= DAILY_PROFIT_TARGET:
            print('[ENTRY GUARD] combined extended/regular realized daily limit; exits remain active')
            return True
    # Re-read after exits; include all broker pending orders in exposure gating.
    pos, orders = positions(), open_orders()
    if orders:
        print('[ENTRY GUARD] broker has pending orders; entries paused')
        return True
    for symbol in list(exit_agent.high_water):
        if symbol not in pos:
            exit_agent.clear(symbol)
    regime = assess_market_regime(bars_by_symbol, MARKET_BENCHMARKS)
    print(f"[MARKET REGIME] {'PASS' if regime.allowed else 'BLOCK'}: {regime.reason}; weak={list(regime.weak_benchmarks)}")
    catalyst_map = {}
    if ADVANCED_SYSTEM_ENABLED and RESEARCH_GATE_ENABLED:
        try:
            catalyst_map = research_gate.scan_watchlist(eligible_symbols)
            active_catalysts = sum(1 for value in catalyst_map.values() if value.get("count", 0))
            risky_catalysts = sum(1 for value in catalyst_map.values() if value.get("risky_count", 0))
            print(
                f"[CATALYST SCANNER] active={active_catalysts} risky={risky_catalysts} "
                f"symbols={len(catalyst_map)}"
            )
        except Exception as exc:
            print(f"[CATALYST SCANNER] unavailable {type(exc).__name__}; price strategies continue")
            catalyst_map = {}

    ranked = scout.rank({s: b for s, b in bars_by_symbol.items() if s in eligible_symbols and s not in pos})
    # Batch executable quotes before allocating the scarce full-review slots.
    # Otherwise the same three technically attractive but unusable names can
    # repeatedly starve valid alternatives and calibration collection.
    quote_map = {}
    quote_rejections = {}
    if LEVEL1_QUOTES_ENABLED and ranked:
        quote_map = cycle_quote_agent.fetch([item.symbol for item in ranked])
        quote_rejections = prefilter_entry_quotes(ranked, quote_map,
            now=datetime.now(timezone.utc), max_age_seconds=MAX_QUOTE_AGE_SECONDS,
            max_spread_bps=MAX_SPREAD_BPS, max_dislocation_pct=MAX_QUOTE_DISLOCATION_PCT,
            expected_feed=feed, extended=session is not None,
            extra_check=(lambda quote: extended_quote_valid(quote, session)) if session else None)
        print(f"[QUOTE PREFILTER] feed={feed.value} eligible={len(ranked)-len(quote_rejections)}/{len(ranked)} "
              f"blocked={len(quote_rejections)} sample={list(quote_rejections.items())[:3]}")
    plan_cache = {}
    def technical_plan(item):
        if item.symbol not in plan_cache:
            plan_cache[item.symbol] = build_technical_plan(
                bars_by_symbol[item.symbol],
                take_profit_pct=TAKE_PROFIT_PCT,
                stop_loss_pct=STOP_LOSS_PCT,
                min_volume_ratio=MIN_RELATIVE_VOLUME,
                min_reward_risk=MIN_REWARD_RISK,
                max_atr_pct=MAX_ATR_PCT,
            )
        return plan_cache[item.symbol]

    def precheck(item, strategy):
        if item.symbol in quote_rejections:
            return False, "level-1 quote: " + quote_rejections[item.symbol]
        try:
            plan = technical_plan(item)
        except (ValueError, TypeError) as exc:
            return False, "technical plan unavailable: " + str(exc)
        return strategy_quality_decision(
            strategy, item, plan, min_volume_ratio=MIN_RELATIVE_VOLUME,
            max_atr_pct=MAX_ATR_PCT,
        )

    if ADVANCED_SYSTEM_ENABLED:
        routed = advanced_router.route(
            ranked, bars_by_symbol, advanced_regime, catalysts=catalyst_map,
            quality_check=precheck,
            recovery_calibration=PAPER_ONLY and advanced_store.rolling_trade_health()["negative"],
        )
        rejected_count = len(advanced_router.last_quality_rejections)
        print(f"[ROUTER QUALITY] {len(routed)} ranked candidates; {rejected_count} symbols with rejected specialist nominations")
        candidates = [candidate.opportunity for candidate in routed]
        routed_strategy = {
            candidate.opportunity.symbol: candidate.strategy for candidate in routed
        }
    else:
        candidates = scout.candidates([item for item in ranked if item.symbol not in quote_rejections])
        routed_strategy = {item.symbol: "dip_reversal" for item in candidates}
    selected = {item.symbol for item in candidates}
    for item in ranked:
        if item.symbol not in selected:
            if item.symbol in quote_rejections:
                reason = "level-1 quote: " + quote_rejections[item.symbol]
            elif ADVANCED_SYSTEM_ENABLED and item.symbol in advanced_router.last_quality_rejections:
                reason = "router quality: " + "; ".join(advanced_router.last_quality_rejections[item.symbol])
            elif item.price > item.trigger_price:
                reason = 'dip threshold not met'
            elif not item.reversal_confirmed:
                reason = 'dip still falling; reversal not confirmed'
            elif item.signal.score < MIN_SIGNAL_SCORE:
                reason = 'signal score below minimum'
            else:
                reason = 'eligible setup outside scout top selection'
            journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                 market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                 decision='REJECT', rejection_reason=reason)
            if ADVANCED_SYSTEM_ENABLED:
                basic_features = build_feature_vector(item, regime=advanced_regime)
                basic_features["bar_feed"] = feed.value
                catalyst = catalyst_map.get(item.symbol, {})
                basic_features["news_count"] = int(catalyst.get("count", 0) or 0)
                basic_features["catalyst_risky"] = int(catalyst.get("risky_count", 0) or 0) > 0
                portfolio_assessment = advanced_portfolio.assess(
                    item.symbol, pos, bars_by_symbol
                )
                shadow_meta = advanced_engine.evaluate(
                    basic_features, advanced_regime, portfolio_assessment
                )
                advanced_store.record_opportunity(
                    symbol=item.symbol,
                    decision="REJECT_PREFILTER",
                    strategy=shadow_meta.strategy,
                    regime=advanced_regime.name,
                    price=item.price,
                    score=item.signal.score,
                    probability=shadow_meta.probability,
                    expected_value_pct=shadow_meta.expected_value_pct,
                    features=basic_features,
                    reason=reason,
                )
    print('[SCOUT] ' + ', '.join(
        f"{item.symbol}:{item.signal.score}:{'SELECTED' if item.symbol in selected else 'WAIT'}"
        for item in ranked[:5]))
    if ADVANCED_SYSTEM_ENABLED and candidates:
        print('[STRATEGY ROUTER] ' + ', '.join(
            f"{item.symbol}:{routed_strategy.get(item.symbol, 'unknown')}"
            for item in candidates
        ))
    if LEVEL1_QUOTES_ENABLED and candidates:
        # Recheck only selected names below; prefilter already fetched the batch.
        print(f"[LEVEL1 QUOTES] selected={len(candidates)} feed={feed.value}")
    # Execute in rank order, rather than watchlist order.
    for item in candidates:
        quote = quote_map.get(item.symbol)
        if session is not None and (not LEVEL1_QUOTES_ENABLED or not extended_quote_valid(quote, session)):
            print(f'[EXTENDED QUOTE] {item.symbol} BLOCK: requires fresh current-session executable quote, tight spread, and time to fill')
            continue
        if session is not None and not extended_asset_ok(item.symbol, session):
            print(f'[EXTENDED ASSET] {item.symbol} BLOCK: broker eligibility not confirmed')
            continue
        if LEVEL1_QUOTES_ENABLED:
            reason = entry_quote_rejection(quote, item.price, now=datetime.now(timezone.utc),
                max_age_seconds=MAX_QUOTE_AGE_SECONDS, max_spread_bps=MAX_SPREAD_BPS,
                max_dislocation_pct=MAX_QUOTE_DISLOCATION_PCT, extended=session is not None, expected_feed=feed)
            if reason:
                journal.record_cycle(symbol=item.symbol, current_price=item.price,
                    market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                    decision='REJECT', rejection_reason='level-1 quote: ' + reason)
                print(f"[LEVEL1 GATE] {item.symbol} BLOCK: {reason}")
                continue
            print(f"[LEVEL1 GATE] {item.symbol} PASS feed={quote.feed} "
                  f"bid={quote.bid:.4f} ask={quote.ask:.4f} spread={quote.spread_bps:.2f}bps")
        if not regime.allowed:
            journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                 market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                 decision='REJECT', rejection_reason='market regime: ' + regime.reason)
            continue
        try:
            plan = technical_plan(item)
        except (ValueError, TypeError) as exc:
            journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                 market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                 decision='REJECT', rejection_reason='technical gate unavailable: ' + str(exc))
            continue
        pre_strategy = routed_strategy.get(item.symbol, "dip_reversal")
        if ADVANCED_SYSTEM_ENABLED:
            quality_allowed, quality_reason = strategy_quality_decision(
                pre_strategy,
                item,
                plan,
                min_volume_ratio=MIN_RELATIVE_VOLUME,
                max_atr_pct=MAX_ATR_PCT,
            )
        else:
            quality_allowed, quality_reason = plan.allowed, plan.reason
        print(f"[QUALITY GATE] {item.symbol} {'PASS' if quality_allowed else 'BLOCK'} "
              f"strategy={pre_strategy} rr={plan.reward_risk:.2f} "
              f"vol={plan.volume_ratio:.2f}x atr={plan.atr_pct*100:.2f}% "
              f"vwap={'YES' if plan.vwap_reclaimed else 'NO'} reason={quality_reason}")
        if not quality_allowed:
            journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                 market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                 decision='REJECT', rejection_reason='technical gate: ' + quality_reason)
            continue
        intraday = None
        if INTRADAY_CONTEXT_ENABLED:
            intraday = intraday_context.fetch(item.symbol, session=session, feed=feed)
            rvol_text = f"{intraday.relative_volume:.2f}x" if intraday.relative_volume is not None else "n/a"
            vwap_text = f"{intraday.vwap:.2f}" if intraday.vwap is not None else "n/a"
            print(f"[INTRADAY CONTEXT] {item.symbol} {'PASS' if intraday.allowed else 'BLOCK'} "
                  f"alignment={intraday.alignment} vwap={vwap_text} rvol={rvol_text} reason={intraday.reason}")
            if not intraday.allowed:
                journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                     market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                     decision='REJECT', rejection_reason='intraday context: ' + intraday.reason)
                continue
        intelligence = None
        if INTELLIGENCE_GATE_ENABLED:
            intelligence = decision_intelligence.review(item.symbol, current_price=item.price)
            tech = intelligence.technical
            fundamentals = intelligence.fundamentals
            rr_text = f"{tech.reward_risk:.2f}" if tech.reward_risk is not None else "n/a"
            pe_text = f"{fundamentals.pe_ratio:.1f}" if fundamentals.pe_ratio is not None else "n/a"
            confidence_text = (
                f"{fundamentals.match_confidence_pct:.0f}%"
                if fundamentals.match_confidence_pct is not None else "n/a"
            )
            print(
                f"[DECISION INTELLIGENCE] {item.symbol} "
                f"{'PASS' if intelligence.allowed else 'BLOCK'} "
                f"trend={tech.trend} sma50={tech.sma50 if tech.sma50 is not None else 'n/a'} "
                f"sma200={tech.sma200 if tech.sma200 is not None else 'n/a'} "
                f"rsi={tech.rsi if tech.rsi is not None else 'n/a'} "
                f"macd={tech.macd_state} rr={rr_text} pe={pe_text} "
                f"screen={confidence_text} reason={intelligence.reason}"
            )
            if not intelligence.allowed:
                journal.record_cycle(
                    symbol=item.symbol,
                    current_price=item.price,
                    market_data=bar_data(bars_by_symbol[item.symbol]),
                    signal=item.signal,
                    decision='REJECT',
                    rejection_reason='decision intelligence: ' + intelligence.reason,
                )
                continue
        research = None
        if RESEARCH_GATE_ENABLED:
            try:
                research = research_gate.review(item.symbol)
            except Exception as exc:
                journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                     market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                     decision='REJECT', rejection_reason='research gate unavailable: ' + type(exc).__name__)
                print(f"[RESEARCH GATE] {item.symbol} BLOCK: unavailable {type(exc).__name__}")
                continue
            print(f"[RESEARCH GATE] {item.symbol} {'PASS' if research.allowed else 'BLOCK'} "
                  f"news={len(research.news_headlines)} filings={len(research.recent_filings)} "
                  f"reason={research.reason}")
            if not research.allowed:
                journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                     market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                     decision='REJECT', rejection_reason='research gate: ' + research.reason)
                continue
        # Research/technical checks may take seconds or longer. Refresh the executable
        # quote before computing costs and qualification; never use a stale first quote.
        if LEVEL1_QUOTES_ENABLED:
            quote = cycle_quote_agent.fetch([item.symbol]).get(item.symbol)
            now = datetime.now(timezone.utc)
            reason = entry_quote_rejection(quote, item.price, now=now,
                max_age_seconds=MAX_QUOTE_AGE_SECONDS, max_spread_bps=MAX_SPREAD_BPS,
                max_dislocation_pct=MAX_QUOTE_DISLOCATION_PCT, extended=session is not None, expected_feed=feed)
            if not reason and session is not None and not extended_quote_valid(quote, session):
                reason = "extended session quote no longer eligible"
            if not reason and (now - bars_by_symbol[item.symbol].index[-1].to_pydatetime()).total_seconds() > MAX_BAR_AGE_SECONDS:
                reason = "completed bar expired during qualification"
            if reason:
                print(f"[EXECUTION QUOTE] {item.symbol} BLOCK: {reason}")
                journal.record_cycle(symbol=item.symbol, current_price=item.price,
                    market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                    decision='REJECT', rejection_reason='execution quote: ' + reason)
                continue
            print(f"[EXECUTION QUOTE] {item.symbol} PASS feed={quote.feed} spread={quote.spread_bps:.2f}bps")
        if ADVANCED_SYSTEM_ENABLED:
            features = build_feature_vector(
                item,
                plan=plan,
                intraday=intraday,
                intelligence=intelligence,
                research=research,
                regime=advanced_regime,
                quote=quote,
            )
            features["bar_feed"] = feed.value
            portfolio_assessment = advanced_portfolio.assess(
                item.symbol, pos, bars_by_symbol
            )
            meta = advanced_engine.evaluate(
                features, advanced_regime, portfolio_assessment,
                preferred_strategy=pre_strategy,
                allow_paper_recovery=PAPER_ONLY and not pos and quote is not None and quote.available,
            )
            vote_text = ",".join(
                f"{vote.name}:{vote.score:.0f}" for vote in meta.votes[:3]
            )
            print(
                f"[META DECISION] {item.symbol} {'PASS' if meta.allowed else 'BLOCK'} "
                f"strategy={meta.strategy} regime={meta.regime} "
                f"p={meta.probability:.3f} ev={meta.expected_value_pct:.3f}% "
                f"cal_n={meta.calibration_sample} votes={vote_text} "
                f"portfolio={meta.portfolio_reason} reason={meta.reason}"
            )
            advanced_store.record_opportunity(
                symbol=item.symbol,
                decision="ADVANCED_PASS" if meta.allowed else "ADVANCED_BLOCK",
                strategy=meta.strategy,
                regime=meta.regime,
                price=item.price,
                score=item.signal.score,
                probability=meta.probability,
                expected_value_pct=meta.expected_value_pct,
                features=features,
                reason=meta.reason,
            )
            # Separate extended-hours calibration must prove positive net returns before any new exposure.
            if session is not None and meta.allowed:
                recent = advanced_store.calibration(meta.strategy, meta.regime, minimum=50,
                    since=(datetime.now(timezone.utc)-timedelta(days=14)).isoformat(), verified_only=True)
                if recent['probability'] is None or recent['probability'] < ADVANCED_MIN_PROBABILITY or recent['expectancy_pct'] is None or recent['expectancy_pct'] <= max(0.10, float(quote.spread_bps)/100):
                    print(f'[EXTENDED EVIDENCE] {item.symbol} BLOCK verified={recent["sample"]}/50; positive net evidence required')
                    continue
            if not meta.allowed:
                journal.record_cycle(
                    symbol=item.symbol,
                    current_price=item.price,
                    market_data=bar_data(bars_by_symbol[item.symbol]),
                    signal=item.signal,
                    decision='REJECT',
                    rejection_reason='advanced meta-decision: ' + meta.reason,
                )
                continue
        else:
            meta = None

        recovery_probe = meta is not None and meta.recovery_probe
        # Count durable broker intents, not fills, so a restart, rejection or
        # ambiguous submission cannot permit a second recovery attempt that day.
        entry_cap = min(MAX_DAILY_ENTRIES, 1) if recovery_probe else MAX_DAILY_ENTRIES
        block = execution.entry_block(item.symbol, cooldown_minutes=ENTRY_COOLDOWN_MINUTES,
                                      daily_entries=entry_cap, **({"trade_day_start": day_start(datetime.now(timezone.utc))} if EXTENDED_HOURS_ENABLED else {}))
        if recovery_probe and pos:
            block = "paper recovery requires a flat portfolio"
        if recovery_probe and block:
            print(f"[PAPER RECOVERY] {item.symbol} BLOCK: {block}")
        risk = risk_agent.assess(score=item.signal.score, positions=pos, daily_pnl=pnl,
                                 stop_loss_pct=STOP_LOSS_PCT)
        if block or not risk.approved:
            journal.record_cycle(symbol=item.symbol, current_price=item.price,
                                 market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                                 decision='REJECT', rejection_reason=block or risk.reason)
            continue
        rationale_parts = [f"signal_score={item.signal.score}", "technical_quality=passed"]
        if meta is not None:
            rationale_parts.extend([
                f"strategy={meta.strategy}",
                f"regime={meta.regime}",
                f"probability={meta.probability:.3f}",
                f"expected_value_pct={meta.expected_value_pct:.3f}",
            ])
        if intraday is not None:
            rationale_parts.append(f"intraday_alignment={intraday.alignment}")
        if INTELLIGENCE_GATE_ENABLED:
            rationale_parts.append(f"daily_trend={intelligence.technical.trend}")
            rationale_parts.append(
                f"fundamental_screen={intelligence.fundamentals.match_confidence_pct}"
            )
        if RESEARCH_GATE_ENABLED:
            rationale_parts.append("trusted_research=passed")
        if quote is not None and quote.available:
            rationale_parts.append(f"spread_bps={quote.spread_bps:.2f}")
        notional = min(risk.notional, 5.0) if recovery_probe or session is not None else risk.notional
        if recovery_probe:
            rationale_parts.append("paper_recovery_probe=true")
            print(f"[PAPER RECOVERY] {item.symbol} approved bounded probe notional=${notional:.2f}")
        order, notional = submit_buy(
            item.symbol, item.price, notional, item.signal.score,
            rationale="; ".join(rationale_parts),
            reference_price=quote.ask if quote is not None and quote.available else item.price,
            **({"session": session, "quote": quote} if session else {}),
        )
        journal.record_cycle(symbol=item.symbol, current_price=item.price,
                             market_data=bar_data(bars_by_symbol[item.symbol]), signal=item.signal,
                             decision='REJECT' if terminal_without_fill(order) else 'BUY', order=order,
                              rejection_reason='broker terminal without fill' if terminal_without_fill(order) else None)
        # Refresh on next scan rather than assuming a submitted order has filled.
        break
    return True


def run():
    try:
        start_dashboard_feed(journal.path)
    except OSError:
        print('[DASHBOARD] feed unavailable; trading loop continues')
    print(f'Paper agent started. Symbols: {SYMBOLS}')
    print(f'[EXTENDED CONFIG] enabled={EXTENDED_HOURS_ENABLED}; US equities 24/5 where calendar and fresh data authorize; paper-only limits; weekends research only; universe={len(set(SYMBOLS))}')
    broker_equity = account_equity()
    print(f'Broker paper equity: ${broker_equity:,.2f} (not used as strategy bankroll)')
    print(f'Virtual strategy bankroll: ${PAPER_BANKROLL:,.2f}')
    print(f'Entry controls: daily cap={MAX_DAILY_ENTRIES}, cooldown={ENTRY_COOLDOWN_MINUTES}m')
    print(f'Paper sizing profile: {PAPER_TUNING_PROFILE}; trade_cap=${MAX_TRADE_NOTIONAL:.2f}; exposure_cap=${MAX_TOTAL_EXPOSURE:.2f}; max_positions={MAX_OPEN_POSITIONS}')
    print(f'Trusted research gate: {"enabled" if RESEARCH_GATE_ENABLED else "disabled"}; news_lookback={NEWS_LOOKBACK_MINUTES}m; cache={RESEARCH_CACHE_SECONDS}s')
    print(
        f'Decision intelligence: {"enabled" if INTELLIGENCE_GATE_ENABLED else "disabled"}; '
        f'daily_cache={INTELLIGENCE_CACHE_SECONDS}s; max_pe={SCREEN_MAX_PE:g}; '
        f'min_revenue_growth={SCREEN_MIN_REVENUE_GROWTH_PCT:g}%; '
        f'fundamental_strict={FUNDAMENTAL_GATE_STRICT}; max_chase={MAX_DAILY_CHASE_PCT*100:.2f}%'
    )
    print(
        f'Intraday context: {"enabled" if INTRADAY_CONTEXT_ENABLED else "disabled"}; '
        f'cache={INTRADAY_CONTEXT_CACHE_SECONDS}s; '
        f'max_risk_per_trade={MAX_RISK_PER_TRADE_PCT*100:.2f}%'
    )
    print(
        f'Level-1 quotes: {"enabled" if LEVEL1_QUOTES_ENABLED else "disabled"}; '
        f'max_age={MAX_QUOTE_AGE_SECONDS}s; max_spread={MAX_SPREAD_BPS:.1f}bps; '
        f'max_dislocation={MAX_QUOTE_DISLOCATION_PCT*100:.2f}%'
    )
    print(
        f'Advanced system: {"enabled" if ADVANCED_SYSTEM_ENABLED else "disabled"}; '
        f'min_strategy={ADVANCED_MIN_STRATEGY_SCORE:.0f}; '
        f'min_probability={ADVANCED_MIN_PROBABILITY:.2f}; '
        f'min_ev={ADVANCED_MIN_EV_PCT:.3f}%; '
        f'sector_limit={PORTFOLIO_MAX_SECTOR_POSITIONS}; '
        f'max_corr={PORTFOLIO_MAX_CORRELATION:.2f}; '
        f'challenger_min_n={CHALLENGER_MIN_SAMPLE}'
    )
    print('[RESEARCH QUALITY] verified same-session horizon timestamps; legacy outcomes retained but excluded from production calibration')
    print('[PAPER RECOVERY] enabled: fresh positive calibration, flat portfolio, $5 cap, one durable entry attempt per session; normal risk limits retained')
    print('[AGENT TEAM] Scout, Market Regime, Technical Quality Gate, Multi-Timeframe Intraday Context, Daily Technical Intelligence, SEC Fundamental Scanner, Quant Screen, Strategy Ensemble, Probability Calibration, Meta Decision, Portfolio Correlation Risk, Counterfactual Tracker, Champion-Challenger Lab, Trusted Research, Execution, Risk, Exit, Performance, After-Hours Research, Data Quality, Guardian, Research Validation')
    last_summary_date = last_after_hours_date = None
    broker_audit = PaperOrderAudit(trading)
    while True:
        try:
            opened = run_cycle()
            broker_audit.check(datetime.now(timezone.utc), time.monotonic())
            publish_runtime(journal.path, phase='market_open' if opened is True else ('market_closed' if opened is False else 'clock_unavailable'))
            if opened is False:
                account_equity()
                positions()
            guardian.record_success('runtime')
            guardian.write_status(Path(journal.path).with_name('guardian_status.json'))
            current_date = datetime.now(timezone.utc).date()
            if opened and current_date != last_summary_date:
                daily_summary()
                last_summary_date = current_date
            if opened is False and current_date != last_after_hours_date:
                publish_runtime(journal.path, phase='research')
                run_after_hours_learning()
                publish_runtime(journal.path, phase='market_closed')
                last_after_hours_date = current_date
            time.sleep(max(POLL_SECONDS, 1))
        except KeyboardInterrupt:
            print('Stopped.')
            break
        except Exception as exc:
            guardian.record_failure('runtime')
            print(f'[error] {type(exc).__name__}: {exc}')
            time.sleep(max(POLL_SECONDS, 30))


if __name__ == '__main__':
    run()



