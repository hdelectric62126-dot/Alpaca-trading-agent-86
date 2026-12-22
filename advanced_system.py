"""Advanced, paper-only decision architecture.

This module adds a persistent feature store, counterfactual tracking, market
regime classification, strategy-ensemble scoring, probability calibration,
portfolio correlation controls, and champion/challenger research. It never
imports a broker client and cannot submit orders.

Design rule: models may propose and rank; deterministic risk/guardian controls
retain final authority.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import statistics
from zoneinfo import ZoneInfo

import pandas as pd
from universe import SECTOR_LOOKUP


SECTOR_MAP = {
    "AMD": "semiconductors",
    "NVDA": "semiconductors",
    "TSM": "semiconductors",
    "AVGO": "semiconductors",
    "AAPL": "technology",
    "MSFT": "technology",
    "META": "communication",
    "GOOGL": "communication",
    "AMZN": "consumer",
    "TSLA": "consumer",
    "JPM": "financials",
    "BAC": "financials",
    "XOM": "energy",
    "CVX": "energy",
    "LLY": "healthcare",
    "UNH": "healthcare",
    "CAT": "industrials",
    "GE": "industrials",
    "WMT": "consumer_staples",
    "COST": "consumer_staples",
    "SPY": "benchmark",
    "QQQ": "benchmark",
}
SECTOR_MAP.update(SECTOR_LOOKUP)


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _utc_now(now=None) -> datetime:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("time must be timezone-aware")
    return now.astimezone(timezone.utc)


def _mean(values):
    values = [float(x) for x in values if x is not None and _finite(x)]
    return statistics.fmean(values) if values else None


@dataclass(frozen=True)
class RegimeSnapshot:
    name: str
    trend: str
    volatility: str
    breadth: float
    benchmark_momentum_pct: float
    atr_pct: float
    usable_benchmarks: int


@dataclass(frozen=True)
class StrategyVote:
    name: str
    score: float
    reason: str


@dataclass(frozen=True)
class MetaDecision:
    allowed: bool
    strategy: str
    regime: str
    probability: float
    expected_value_pct: float
    calibration_sample: int
    portfolio_reason: str
    reason: str
    votes: tuple[StrategyVote, ...]
    recovery_probe: bool = False


class AdvancedFeatureStore:
    """SQLite-backed observation store using the existing journal connection."""

    HORIZONS = (5, 15, 30, 60)

    def __init__(self, connection):
        self.db = connection
        self._create_tables()

    def _create_tables(self):
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS advanced_opportunities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observed_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                decision TEXT NOT NULL,
                strategy TEXT NOT NULL,
                regime TEXT NOT NULL,
                price REAL NOT NULL,
                score REAL NOT NULL,
                probability REAL NOT NULL,
                expected_value_pct REAL NOT NULL,
                features_json TEXT NOT NULL,
                reason TEXT,
                outcome_5m_pct REAL,
                outcome_15m_pct REAL,
                outcome_30m_pct REAL,
                outcome_60m_pct REAL,
                max_favorable_60m_pct REAL,
                max_adverse_60m_pct REAL,
                resolved_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_advanced_opportunities_time
                ON advanced_opportunities(observed_at);
            CREATE INDEX IF NOT EXISTS idx_advanced_opportunities_symbol
                ON advanced_opportunities(symbol, observed_at);

            CREATE TABLE IF NOT EXISTS champion_challengers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                generated_at TEXT NOT NULL,
                strategy TEXT NOT NULL,
                regime TEXT NOT NULL,
                sample_size INTEGER NOT NULL,
                win_rate_pct REAL NOT NULL,
                expectancy_pct REAL NOT NULL,
                baseline_expectancy_pct REAL NOT NULL,
                status TEXT NOT NULL,
                parameters_json TEXT NOT NULL,
                reason TEXT NOT NULL
            );
            """
        )
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(advanced_opportunities)")}
        for horizon in self.HORIZONS:
            name = f"outcome_{horizon}m_verified"
            if name not in columns:
                self.db.execute(f"ALTER TABLE advanced_opportunities ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_advanced_verified_calibration ON advanced_opportunities(strategy, regime, outcome_30m_verified, observed_at)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_advanced_pending ON advanced_opportunities(observed_at) WHERE resolved_at IS NULL")
        self.db.commit()

    def record_opportunity(
        self,
        *,
        symbol,
        decision,
        strategy,
        regime,
        price,
        score,
        probability,
        expected_value_pct,
        features,
        reason="",
        now=None,
        dedupe_seconds=90,
    ):
        now = _utc_now(now)
        symbol = str(symbol).strip().upper()
        if not symbol or not _finite(price) or float(price) <= 0:
            raise ValueError("valid symbol and price required")
        cutoff = (now - timedelta(seconds=int(dedupe_seconds))).isoformat()
        existing = self.db.execute(
            """SELECT id FROM advanced_opportunities
               WHERE symbol=? AND decision=? AND strategy=? AND regime=? AND observed_at>=?
               ORDER BY id DESC LIMIT 1""",
            (symbol, str(decision), str(strategy), str(regime), cutoff),
        ).fetchone()
        if existing:
            return int(existing["id"])

        payload = json.dumps(features, sort_keys=True, allow_nan=False)
        with self.db:
            cur = self.db.execute(
                """INSERT INTO advanced_opportunities
                   (observed_at,symbol,decision,strategy,regime,price,score,
                    probability,expected_value_pct,features_json,reason,
                    max_favorable_60m_pct,max_adverse_60m_pct)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    now.isoformat(), symbol, str(decision), str(strategy), str(regime),
                    float(price), float(score), float(probability),
                    float(expected_value_pct), payload, str(reason)[:2000], 0.0, 0.0,
                ),
            )
        return int(cur.lastrowid)

    def update_counterfactuals(self, current_prices: dict[str, float], *, now=None,
                               price_times=None, session=None, regular_only=False, price_feed=None):
        """Observe only completed same-session prices within a three-minute horizon tolerance.

        No missing horizon is filled from a later scan. Existing unverified
        historical outcomes remain available for audit, not broker recovery.
        """
        now = _utc_now(now)
        eastern = ZoneInfo("America/New_York")
        rows = self.db.execute(
            """SELECT * FROM advanced_opportunities
               WHERE resolved_at IS NULL
               ORDER BY observed_at"""
        ).fetchall()
        updated = 0
        with self.db:
            for row in rows:
                symbol = row["symbol"]
                observed = datetime.fromisoformat(row["observed_at"]).astimezone(timezone.utc)
                elapsed = (now - observed).total_seconds() / 60.0
                if elapsed < 0:
                    continue
                same_session = now.astimezone(eastern).date() == observed.astimezone(eastern).date()
                if session is not None:
                    same_session = session.contains(now) and session.contains(observed) and row['regime'].startswith(session.prefix)
                elif regular_only:
                    same_session = same_session and not row['regime'].startswith('extended:')
                updates = {}
                if not same_session or elapsed > 63:
                    # Stale/missing symbols and overnight rows must not
                    # accumulate forever or receive an invented historical outcome.
                    updates["resolved_at"] = now.isoformat()
                else:
                    value = current_prices.get(symbol)
                    if price_feed is not None:
                        # Preserve old IEX cohorts without mixing future SIP/BOATS observations.
                        try:
                            source = json.loads(row["features_json"]).get("bar_feed")
                        except (ValueError, TypeError, AttributeError):
                            source = None
                        if source is None:
                            source = ("sip" if row['regime'].endswith(':sip') else
                                      "boats" if row['regime'].startswith('extended:overnight:') else "iex")
                        if source != price_feed:
                            value = None
                    price_at = (price_times or {}).get(symbol) if price_times is not None else now
                    if _finite(value) and float(value) > 0 and price_at is not None:
                        price_at = _utc_now(price_at)
                        age = (now - price_at).total_seconds()
                        offset = (price_at - observed).total_seconds() / 60.0
                        if 0 <= age <= 180 and 0 <= offset <= 63 and (session.contains(price_at) if session is not None else price_at.astimezone(eastern).date() == observed.astimezone(eastern).date()):
                            move_pct = (float(value) / float(row["price"]) - 1.0) * 100.0
                            if offset <= 60:
                                updates["max_favorable_60m_pct"] = max(float(row["max_favorable_60m_pct"] or 0.0), move_pct)
                                updates["max_adverse_60m_pct"] = min(float(row["max_adverse_60m_pct"] or 0.0), move_pct)
                            for horizon in self.HORIZONS:
                                field = f"outcome_{horizon}m_pct"
                                if horizon <= offset <= horizon + 3 and row[field] is None:
                                    updates[field] = move_pct
                                    # Only a supplied market-data timestamp is verified.
                                    updates[f"outcome_{horizon}m_verified"] = int(price_times is not None)
                    if elapsed >= 63:
                        updates["resolved_at"] = now.isoformat()
                if not updates:
                    continue
                assignments = ", ".join(f"{key}=?" for key in updates)
                self.db.execute(
                    f"UPDATE advanced_opportunities SET {assignments} WHERE id=?",
                    list(updates.values()) + [row["id"]],
                )
                updated += 1
        return updated

    def calibration(self, strategy, regime, *, horizon=30, minimum=20, since=None, verified_only=False):
        if horizon not in self.HORIZONS:
            raise ValueError("unsupported calibration horizon")
        field = f"outcome_{horizon}m_pct"
        # Only decisions that reached the complete entry-quality pipeline are
        # useful for calibrating the actual strategy. REJECT_PREFILTER rows
        # never passed the gates and previously polluted the probability model.
        rows = self.db.execute(
            f"""SELECT symbol, observed_at, {field} AS outcome
                FROM advanced_opportunities
                WHERE strategy=? AND regime=?
                  AND decision IN ('ADVANCED_PASS', 'ADVANCED_BLOCK')
                  AND {field} IS NOT NULL
                  AND (? IS NULL OR observed_at>=?)
                  AND (?=0 OR outcome_{horizon}m_verified=1)
                ORDER BY observed_at DESC LIMIT 5000""",
            (strategy, regime, since, since, int(verified_only)),
        ).fetchall()
        # Repeated scans of one stock a minute are not independent trials.
        # Take at most one per symbol per outcome horizon. Do not report the
        # unthinned count as statistically independent evidence.
        last_selected = {}
        outcomes = []
        for row in rows:
            if not _finite(row["outcome"]):
                continue
            observed = datetime.fromisoformat(row["observed_at"])
            previous = last_selected.get(row["symbol"])
            if previous is not None and (previous - observed).total_seconds() < horizon * 60:
                continue
            outcomes.append(float(row["outcome"]))
            last_selected[row["symbol"]] = observed
            if len(outcomes) >= 500:
                break
        if len(outcomes) < minimum:
            return {"sample": len(outcomes), "probability": None, "expectancy_pct": None}
        # Treat +0.05% as a small friction buffer rather than labeling every
        # microscopic positive move a success.
        wins = sum(value > 0.05 for value in outcomes)
        prior_strength = 12.0
        probability = (wins + prior_strength * 0.5) / (len(outcomes) + prior_strength)
        return {
            "sample": len(outcomes),
            "probability": probability,
            "expectancy_pct": statistics.fmean(outcomes),
        }

    def estimated_round_trip_cost_pct(self):
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(paper_trades)")}
        if not {"entry_slippage_bps", "exit_slippage_bps"}.issubset(columns):
            return 0.04
        rows = self.db.execute(
            """SELECT entry_slippage_bps, exit_slippage_bps FROM paper_trades
               WHERE status='CLOSED' AND fill_verified=1
               ORDER BY closed_at DESC LIMIT 100"""
        ).fetchall()
        costs = []
        for row in rows:
            entry = row["entry_slippage_bps"]
            exit_ = row["exit_slippage_bps"]
            if _finite(entry) and _finite(exit_):
                costs.append(max(0.0, float(entry)) + max(0.0, float(exit_)))
        if not costs:
            return 0.04
        return min(1.0, statistics.fmean(costs) / 100.0)

    def rolling_trade_health(self, minimum=20, limit=50):
        rows = self.db.execute(
            """SELECT realized_pnl FROM paper_trades
               WHERE status='CLOSED' AND fill_verified=1 AND realized_pnl IS NOT NULL
               ORDER BY closed_at DESC LIMIT ?""",
            (int(limit),),
        ).fetchall()
        values = [float(row["realized_pnl"]) for row in rows if _finite(row["realized_pnl"])]
        return {
            "sample": len(values),
            "expectancy": statistics.fmean(values) if values else None,
            "negative": len(values) >= minimum and statistics.fmean(values) <= 0,
        }


class MarketRegimeClassifier:
    def classify(self, bars_by_symbol, benchmarks=("SPY", "QQQ")):
        votes = []
        momentums = []
        atrs = []
        for symbol in benchmarks:
            bars = bars_by_symbol.get(symbol)
            if bars is None or len(bars) < 20:
                continue
            closes = bars["close"].astype(float)
            highs = bars["high"].astype(float)
            lows = bars["low"].astype(float)
            latest = float(closes.iloc[-1])
            fast = float(closes.tail(5).mean())
            slow = float(closes.tail(20).mean())
            momentum = (latest / float(closes.iloc[-10]) - 1.0) * 100.0
            previous = closes.shift(1)
            tr = pd.concat(
                [
                    highs - lows,
                    (highs - previous).abs(),
                    (lows - previous).abs(),
                ],
                axis=1,
            ).max(axis=1)
            atr_pct = float(tr.tail(14).mean() / latest)
            bullish = latest > fast > slow
            bearish = latest < fast < slow
            votes.append(1 if bullish else (-1 if bearish else 0))
            momentums.append(momentum)
            atrs.append(atr_pct)

        if not votes:
            return RegimeSnapshot("unknown", "unknown", "unknown", 0.0, 0.0, 0.0, 0)

        breadth = sum(v > 0 for v in votes) / len(votes)
        avg_momentum = statistics.fmean(momentums)
        avg_atr = statistics.fmean(atrs)
        if all(v > 0 for v in votes):
            trend = "bullish"
        elif all(v < 0 for v in votes):
            trend = "bearish"
        else:
            trend = "mixed"

        volatility = "high" if avg_atr >= 0.0030 else ("low" if avg_atr <= 0.0010 else "normal")
        if trend == "bullish":
            name = "bull_trend_high_vol" if volatility == "high" else "bull_trend"
        elif trend == "bearish":
            name = "bear_trend_high_vol" if volatility == "high" else "bear_trend"
        else:
            name = "range_high_vol" if volatility == "high" else "range"

        return RegimeSnapshot(
            name=name,
            trend=trend,
            volatility=volatility,
            breadth=breadth,
            benchmark_momentum_pct=avg_momentum,
            atr_pct=avg_atr,
            usable_benchmarks=len(votes),
        )


class StrategyEnsemble:
    """Several transparent strategy specialists competing for each setup."""

    def vote(self, features):
        score = float(features.get("signal_score", 0.0))
        dip = float(features.get("dip_pct", 0.0))
        rsi = float(features.get("rsi", 50.0))
        momentum = float(features.get("momentum_pct", 0.0))
        rvol = float(features.get("relative_volume", 0.0) or 0.0)
        above_vwap = float(features.get("price_vs_vwap_pct", 0.0)) >= 0
        intraday = str(features.get("intraday_alignment", "unknown"))
        daily = str(features.get("daily_trend", "unknown"))
        latest_green = bool(features.get("latest_green", False))
        near_resistance = float(features.get("room_to_resistance_pct", 99.0)) <= 0.35

        dip_reversal = min(
            100.0,
            score
            + (10 if dip >= 0.0035 else 0)
            + (10 if 30 <= rsi <= 55 else -8)
            + (8 if latest_green else -10),
        )
        momentum_score = max(
            0.0,
            min(
                100.0,
                45
                + min(25, max(-20, momentum * 5000))
                + (15 if rvol >= 1.2 else -10)
                + (10 if above_vwap else -15)
                + (10 if intraday == "bullish" else 0),
            ),
        )
        breakout = max(
            0.0,
            min(
                100.0,
                40
                + (20 if near_resistance else 0)
                + (20 if rvol >= 1.3 else 0)
                + (10 if latest_green else -10)
                + (10 if momentum > 0 else -10),
            ),
        )
        mean_reversion = max(
            0.0,
            min(
                100.0,
                45
                + (20 if dip >= 0.0035 else -10)
                + (15 if rsi <= 45 else -5)
                + (10 if latest_green else -10)
                + (10 if intraday != "bearish" else -20),
            ),
        )
        trend_following = max(
            0.0,
            min(
                100.0,
                40
                + (20 if intraday == "bullish" else -15)
                + (15 if daily == "uptrend" else -10)
                + (15 if above_vwap else -10)
                + (10 if momentum > 0 else -5),
            ),
        )
        research_state = features.get("research_passed")
        research_adjustment = 10 if research_state is True else (-25 if research_state is False else 0)
        catalyst = max(
            0.0,
            min(
                100.0,
                50
                + min(40, int(features.get("news_count", 0)) * 18)
                + min(15, int(features.get("filing_count", 0)) * 5)
                + research_adjustment
                - (40 if features.get("catalyst_risky") else 0),
            ),
        )

        votes = (
            StrategyVote("dip_reversal", dip_reversal, "dip + recovery + signal quality"),
            StrategyVote("momentum", momentum_score, "momentum + RVOL + VWAP alignment"),
            StrategyVote("breakout", breakout, "resistance proximity + participation"),
            StrategyVote("mean_reversion", mean_reversion, "deviation + RSI + reversal"),
            StrategyVote("trend_following", trend_following, "intraday/daily trend alignment"),
            StrategyVote("catalyst", catalyst, "news/filing catalyst evidence"),
        )
        return tuple(sorted(votes, key=lambda x: (-x.score, x.name)))


@dataclass(frozen=True)
class RoutedCandidate:
    opportunity: object
    strategy: str
    strategy_score: float
    reason: str


class AdvancedOpportunityRouter:
    """Allow independent long-strategy specialists to nominate candidates.

    The legacy dip scout still supplies normalized signal features, but a symbol
    no longer has to be a dip/reversal setup to reach the quality gates.
    """

    def __init__(self, *, minimum_signal_score=60, minimum_strategy_score=65, top_n=5, calibration_store=None, verified_calibration=False):
        self.minimum_signal_score = int(minimum_signal_score)
        self.minimum_strategy_score = float(minimum_strategy_score)
        self.top_n = max(1, int(top_n))
        self.calibration_store = calibration_store
        self.verified_calibration = verified_calibration
        self.last_quality_rejections = {}
        self.ensemble = StrategyEnsemble()

    def route(self, opportunities, bars_by_symbol, regime, catalysts=None, quality_check=None, *,
              recovery_calibration=False, now=None):
        catalysts = catalysts or {}
        self.last_quality_rejections = {}
        routed = []
        evidence = {}
        if self.calibration_store is not None:
            for name in ("dip_reversal", "mean_reversion", "momentum",
                         "breakout", "trend_following", "catalyst"):
                calibration_kwargs = {"verified_only": self.verified_calibration}
                if recovery_calibration:
                    calibration_kwargs.update(minimum=50, verified_only=True,
                        since=(_utc_now(now)-timedelta(days=14)).isoformat())
                evidence[name] = self.calibration_store.calibration(name, regime.name, **calibration_kwargs)

        def priority(vote):
            # Mature positive candidates first, then gather full-gate evidence
            # for under-sampled alternatives, rather than starving them forever.
            calibration = evidence.get(vote.name)
            if calibration is None:
                return (1, 0, vote.score)
            probability = calibration["probability"]
            expectancy = calibration["expectancy_pct"]
            if probability is None or expectancy is None:
                return (1, -calibration["sample"], vote.score)
            return (2 if probability >= 0.50 and expectancy > 0 else 0,
                    expectancy, vote.score)

        for item in opportunities:
            bars = bars_by_symbol.get(item.symbol)
            if bars is None or len(bars) < 20:
                continue
            closes = bars["close"].astype(float)
            latest = float(closes.iloc[-1])
            latest_green = float(bars["close"].iloc[-1]) > float(bars["open"].iloc[-1])
            prior_high = float(bars["high"].astype(float).iloc[-20:-1].max())
            features = build_feature_vector(item, regime=regime)
            catalyst = catalysts.get(item.symbol, {})
            features.update(
                {
                    "latest_green": latest_green,
                    "room_to_resistance_pct": max(0.0, (prior_high / latest - 1.0) * 100.0),
                    "news_count": int(catalyst.get("count", 0) or 0),
                    "catalyst_risky": int(catalyst.get("risky_count", 0) or 0) > 0,
                }
            )
            votes = self.ensemble.vote(features)
            signal_ok = item.signal.score >= self.minimum_signal_score
            above_vwap = item.signal.price_vs_vwap_pct >= 0
            positive_momentum = item.signal.momentum_pct > 0
            rvol = item.signal.volume_ratio
            above_mean = latest >= float(closes.tail(20).mean())
            near_breakout = latest >= prior_high * 0.999

            eligible = []
            for winner in votes:
                strategy_ok = winner.score >= self.minimum_strategy_score
                ready = False
                reason = ""
                if winner.name in {"dip_reversal", "mean_reversion"}:
                    ready = item.entry_ready and signal_ok and strategy_ok
                    reason = "reversal specialist nominated setup"
                elif winner.name == "momentum":
                    ready = (
                        signal_ok and strategy_ok and positive_momentum
                        and above_vwap and rvol >= 1.2 and latest_green
                    )
                    reason = "momentum specialist nominated setup"
                elif winner.name == "breakout":
                    ready = (
                        signal_ok and strategy_ok and near_breakout
                        and rvol >= 1.2 and latest_green
                    )
                    reason = "breakout specialist nominated setup"
                elif winner.name == "trend_following":
                    ready = (
                        signal_ok and strategy_ok and above_mean
                        and above_vwap and positive_momentum and latest_green
                    )
                    reason = "trend specialist nominated setup"
                elif winner.name == "catalyst":
                    news_count = int(features.get("news_count", 0) or 0)
                    catalyst_risky = bool(features.get("catalyst_risky", False))
                    ready = (
                        news_count > 0
                        and not catalyst_risky
                        and item.signal.score >= max(40, self.minimum_signal_score - 20)
                        and strategy_ok
                        and above_vwap
                        and latest_green
                        and rvol >= 1.0
                    )
                    reason = "catalyst specialist nominated setup from fresh watchlist news"
                else:
                    reason = "no specialist nominated setup"

                if ready and quality_check is not None:
                    ready, quality_reason = quality_check(item, winner.name)
                    if not ready:
                        self.last_quality_rejections.setdefault(item.symbol, []).append(
                            f"{winner.name}: {quality_reason}")
                if ready:
                    eligible.append(
                        RoutedCandidate(
                            opportunity=item,
                            strategy=winner.name,
                            strategy_score=winner.score,
                            reason=reason,
                        )
                    )
            if eligible:
                routed.append(max(eligible, key=lambda c: priority(
                    StrategyVote(c.strategy, c.strategy_score, c.reason))))

        routed.sort(
            key=lambda candidate: (
                priority(StrategyVote(candidate.strategy, candidate.strategy_score, candidate.reason)),
                candidate.opportunity.signal.score,
                candidate.opportunity.signal.volume_ratio,
            ),
            reverse=True,
        )
        return routed[: self.top_n]


def strategy_quality_decision(
    strategy,
    item,
    plan,
    *,
    min_volume_ratio=1.0,
    max_atr_pct=0.02,
):
    """Apply quality rules suited to the strategy instead of one universal gate."""
    if strategy in {"dip_reversal", "mean_reversion"}:
        return bool(plan.allowed), plan.reason

    common_failures = []
    if not plan.latest_green:
        common_failures.append("latest completed bar is not green")
    if not plan.vwap_reclaimed:
        common_failures.append("price has not reclaimed VWAP")
    if not plan.recovery_trend_up:
        common_failures.append("recovery trend is not improving")
    if plan.volume_ratio < min_volume_ratio:
        common_failures.append(
            f"relative volume {plan.volume_ratio:.2f}x is below {min_volume_ratio:.2f}x"
        )
    if plan.atr_pct > max_atr_pct:
        common_failures.append(
            f"ATR {plan.atr_pct * 100:.2f}% exceeds {max_atr_pct * 100:.2f}%"
        )

    if strategy == "breakout":
        if float(item.price) < float(plan.resistance) * 0.995:
            common_failures.append("price has not reached the breakout zone")
    elif strategy in {"momentum", "trend_following", "catalyst"}:
        if plan.reward_risk < 0.50:
            common_failures.append(
                f"reward/risk {plan.reward_risk:.2f} is below strategy floor 0.50"
            )

    return (
        not common_failures,
        "strategy-aware quality gate passed"
        if not common_failures
        else "; ".join(common_failures),
    )


class PortfolioRiskModel:
    def __init__(self, *, max_sector_positions=2, max_pair_correlation=0.90):
        self.max_sector_positions = int(max_sector_positions)
        self.max_pair_correlation = float(max_pair_correlation)

    @staticmethod
    def _returns(bars):
        if bars is None or len(bars) < 15:
            return None
        return bars["close"].astype(float).pct_change().dropna()

    def assess(self, symbol, positions, bars_by_symbol):
        sector = SECTOR_MAP.get(symbol, "other")
        same_sector = [
            held for held in positions
            if SECTOR_MAP.get(held, "other") == sector
        ]
        if sector != "other" and len(same_sector) >= self.max_sector_positions:
            return False, f"sector concentration limit reached for {sector}", None

        candidate_returns = self._returns(bars_by_symbol.get(symbol))
        worst = None
        worst_symbol = None
        if candidate_returns is not None:
            for held in positions:
                held_returns = self._returns(bars_by_symbol.get(held))
                if held_returns is None:
                    continue
                aligned = pd.concat(
                    [candidate_returns.rename("candidate"), held_returns.rename("held")],
                    axis=1,
                    join="inner",
                ).dropna()
                if len(aligned) < 12:
                    continue
                corr = float(aligned["candidate"].corr(aligned["held"]))
                if _finite(corr) and (worst is None or corr > worst):
                    worst, worst_symbol = corr, held
        if worst is not None and worst >= self.max_pair_correlation:
            return False, f"correlation {worst:.2f} with open {worst_symbol} exceeds limit", worst
        reason = f"portfolio concentration acceptable; sector={sector}"
        if worst is not None:
            reason += f"; max_corr={worst:.2f}"
        return True, reason, worst


class AdvancedDecisionEngine:
    def __init__(
        self,
        store,
        *,
        take_profit_pct,
        stop_loss_pct,
        minimum_strategy_score=60.0,
        minimum_probability=0.50,
        minimum_expected_value_pct=0.0,
        verified_calibration=False,
    ):
        self.store = store
        self.take_profit_pct = float(take_profit_pct)
        self.stop_loss_pct = float(stop_loss_pct)
        self.minimum_strategy_score = float(minimum_strategy_score)
        self.minimum_probability = float(minimum_probability)
        self.minimum_expected_value_pct = float(minimum_expected_value_pct)
        self.verified_calibration = verified_calibration
        self.ensemble = StrategyEnsemble()

    def evaluate(self, features, regime, portfolio_assessment, *, preferred_strategy=None,
                 allow_paper_recovery=False, now=None):
        votes = self.ensemble.vote(features)
        # The specialist nominated by the router must remain the specialist
        # evaluated by the final gate. Supplemental news/technical features can
        # otherwise change the winner and apply another model's calibration.
        winner = next((v for v in votes if v.name == preferred_strategy), votes[0])
        calibration = self.store.calibration(winner.name, regime.name, verified_only=self.verified_calibration)

        # Conservative prior from deterministic strategy quality. Historical
        # calibration replaces it only after enough observations exist.
        base_probability = max(0.38, min(0.68, 0.38 + winner.score / 100.0 * 0.30))
        probability = (
            float(calibration["probability"])
            if calibration["probability"] is not None
            else base_probability
        )
        historical_cost_pct = self.store.estimated_round_trip_cost_pct()
        spread_bps = features.get("spread_bps")
        quote_feed = str(features.get("quote_feed") or "").lower()
        if quote_feed == "iex":
            # An IEX best bid can be sparse/non-consolidated. The entry gate
            # intentionally does not reject purely on its displayed spread,
            # so the EV model must not silently reuse that spread as cost.
            # Instead, price the ask premium to the latest completed bar,
            # with a conservative 10-bp round-trip simulation floor.
            ask = features.get("ask")
            reference = features.get("bar_reference_price")
            if _finite(ask) and _finite(reference) and float(reference) > 0:
                premium_pct = max(0.0, (float(ask) / float(reference) - 1.0) * 100.0)
                current_spread_cost_pct = max(0.10, 2.0 * premium_pct)
            else:
                # Unknown execution reference is NOT a free fill.
                current_spread_cost_pct = 0.25
        else:
            # Consolidated SIP quotes can use their full observed spread.
            current_spread_cost_pct = (
                max(0.0, float(spread_bps)) / 100.0
                if _finite(spread_bps) else 0.0
            )
        cost_pct = max(historical_cost_pct, current_spread_cost_pct)
        expected_value_pct = (
            probability * self.take_profit_pct * 100.0
            - (1.0 - probability) * self.stop_loss_pct * 100.0
            - cost_pct
        )

        portfolio_ok, portfolio_reason, _ = portfolio_assessment
        failures = []
        if winner.score < self.minimum_strategy_score:
            failures.append(f"best strategy score {winner.score:.1f} below {self.minimum_strategy_score:.1f}")
        if probability < self.minimum_probability:
            failures.append(f"estimated probability {probability:.3f} below {self.minimum_probability:.3f}")
        if expected_value_pct <= self.minimum_expected_value_pct:
            failures.append(f"expected value {expected_value_pct:.3f}% is not positive after costs")
        if not portfolio_ok:
            failures.append(portfolio_reason)

        health = self.store.rolling_trade_health()
        recovery_probe = False
        if health["negative"]:
            # A losing historical regime cannot authorize ordinary entries. For
            # a paper-only recovery probe, evaluate the fresh verified cohort on
            # its own merits rather than additionally requiring the older
            # aggregate to be positive. Retain all score, portfolio, costs and
            # positive-expectancy gates, and the 50-sample requirement.
            cutoff = (_utc_now(now) - timedelta(days=14)).isoformat()
            recent = self.store.calibration(winner.name, regime.name, minimum=50,
                                            since=cutoff, verified_only=True)
            recent_probability = recent["probability"]
            recent_expectancy = recent["expectancy_pct"]
            recent_ev = (
                float(recent_probability) * self.take_profit_pct * 100.0
                - (1.0 - float(recent_probability)) * self.stop_loss_pct * 100.0
                - cost_pct if _finite(recent_probability) else None
            )
            recovery_probe = (
                allow_paper_recovery
                and winner.score >= self.minimum_strategy_score
                and portfolio_ok
                and recent["sample"] >= 50
                and _finite(recent_probability)
                and recent_probability >= self.minimum_probability
                and _finite(recent_expectancy)
                and recent_expectancy > cost_pct
                and _finite(recent_ev)
                and recent_ev > self.minimum_expected_value_pct
            )
            if recovery_probe:
                failures = []
                probability = float(recent_probability)
                expected_value_pct = float(recent_ev)
                calibration = recent
            else:
                evidence = f"fresh verified={recent['sample']}/50"
                if _finite(recent_expectancy):
                    evidence += f" net_observed={recent_expectancy-cost_pct:.3f}%"
                if _finite(recent_ev):
                    evidence += f" modeled_ev={recent_ev:.3f}%"
                failures.append(
                    f"rolling live-paper expectancy is non-positive across {health['sample']} closed trades; "
                    f"recovery requires fresh positive calibration and all ordinary entry gates ({evidence})"
                )

        return MetaDecision(
            allowed=not failures,
            strategy=winner.name,
            regime=regime.name,
            probability=probability,
            expected_value_pct=expected_value_pct,
            calibration_sample=int(calibration["sample"]),
            portfolio_reason=portfolio_reason,
            reason=("bounded paper recovery candidate" if recovery_probe else "advanced meta-decision passed") if not failures else "; ".join(failures),
            votes=votes,
            recovery_probe=recovery_probe,
        )


class ChampionChallengerLab:
    """Automatic nightly research that can promote only to SHADOW, never production."""

    def __init__(self, store, *, minimum_sample=30, verified_only=False):
        self.store = store
        self.minimum_sample = max(10, int(minimum_sample))
        self.verified_only = verified_only

    def run(self, *, now=None):
        now = _utc_now(now)
        rows = self.store.db.execute(
            """SELECT symbol, observed_at, strategy, regime, outcome_30m_pct
               FROM advanced_opportunities
               WHERE outcome_30m_pct IS NOT NULL
                 AND (?=0 OR (outcome_30m_verified=1 AND decision IN ('ADVANCED_PASS','ADVANCED_BLOCK')))
               ORDER BY observed_at DESC LIMIT 5000""", (int(self.verified_only),)
        ).fetchall()
        # One strategy/regime/symbol sample per 30-minute horizon.
        thinned, previous = [], {}
        for row in rows:
            key = (row["strategy"], row["regime"], row["symbol"])
            observed = datetime.fromisoformat(row["observed_at"])
            last = previous.get(key)
            if last is not None and (last - observed).total_seconds() < 1800:
                continue
            thinned.append(row)
            previous[key] = observed
        rows = thinned
        all_outcomes = [
            float(row["outcome_30m_pct"])
            for row in rows
            if _finite(row["outcome_30m_pct"])
        ]
        baseline = statistics.fmean(all_outcomes) if all_outcomes else 0.0

        grouped = {}
        for row in rows:
            outcome = row["outcome_30m_pct"]
            if not _finite(outcome):
                continue
            grouped.setdefault((row["strategy"], row["regime"]), []).append(float(outcome))

        candidates = []
        with self.store.db:
            for (strategy, regime), values in sorted(grouped.items()):
                sample = len(values)
                if sample < self.minimum_sample:
                    continue
                expectancy = statistics.fmean(values)
                win_rate = sum(v > 0.05 for v in values) / sample * 100.0
                qualifies = (
                    sample >= self.minimum_sample
                    and expectancy > baseline + 0.05
                    and expectancy > 0
                    and win_rate >= 52.0
                )
                status = "SHADOW" if qualifies else "RESEARCH"
                parameters = {
                    "strategy": strategy,
                    "regime": regime,
                    "minimum_observations": sample,
                }
                reason = (
                    "qualified for shadow evaluation; production rules unchanged"
                    if qualifies
                    else "evidence does not yet beat the global baseline strongly enough"
                )
                self.store.db.execute(
                    """INSERT INTO champion_challengers
                       (generated_at,strategy,regime,sample_size,win_rate_pct,
                        expectancy_pct,baseline_expectancy_pct,status,
                        parameters_json,reason)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        now.isoformat(), strategy, regime, sample, win_rate,
                        expectancy, baseline, status,
                        json.dumps(parameters, sort_keys=True), reason,
                    ),
                )
                candidates.append(
                    {
                        "strategy": strategy,
                        "regime": regime,
                        "sample": sample,
                        "win_rate_pct": round(win_rate, 2),
                        "expectancy_pct": round(expectancy, 4),
                        "baseline_expectancy_pct": round(baseline, 4),
                        "status": status,
                        "reason": reason,
                    }
                )
        return {
            "generated_at": now.isoformat(),
            "mode": "AUTOMATIC_RESEARCH_SHADOW_ONLY",
            "production_changes": False,
            "observations": len(all_outcomes),
            "baseline_expectancy_pct": round(baseline, 4),
            "candidates": candidates,
        }

    @staticmethod
    def log_summary(report):
        shadow = [x for x in report["candidates"] if x["status"] == "SHADOW"]
        print(
            f"[RESEARCH LAB] observations={report['observations']} "
            f"baseline_30m={report['baseline_expectancy_pct']:.4f}% "
            f"shadow_candidates={len(shadow)}"
        )
        for item in shadow[:5]:
            print(
                f"[CHALLENGER] {item['strategy']} regime={item['regime']} "
                f"n={item['sample']} win={item['win_rate_pct']:.1f}% "
                f"expectancy={item['expectancy_pct']:.4f}% status=SHADOW"
            )


def build_feature_vector(
    item,
    *,
    plan=None,
    intraday=None,
    intelligence=None,
    research=None,
    regime=None,
    quote=None,
):
    features = {
        "signal_score": float(item.signal.score),
        "dip_pct": float(item.signal.dip_pct),
        "rsi": float(item.signal.rsi),
        "price_vs_vwap_pct": float(item.signal.price_vs_vwap_pct),
        "relative_volume": float(item.signal.volume_ratio),
        "momentum_pct": float(item.signal.momentum_pct),
        "reversal_confirmed": bool(item.reversal_confirmed),
    }
    if plan is not None:
        room = max(0.0, (float(plan.resistance) / float(item.price) - 1.0) * 100.0)
        features.update(
            {
                "quality_gate_passed": bool(plan.allowed),
                "technical_reward_risk": float(plan.reward_risk),
                "atr_pct": float(plan.atr_pct),
                "latest_green": bool(plan.latest_green),
                "vwap_reclaimed": bool(plan.vwap_reclaimed),
                "room_to_resistance_pct": room,
            }
        )
    if intraday is not None:
        features.update(
            {
                "intraday_alignment": intraday.alignment,
                "intraday_vwap": intraday.vwap,
                "intraday_rvol": intraday.relative_volume,
                "five_minute_trend": intraday.five_minute.trend if intraday.five_minute else "unknown",
                "fifteen_minute_trend": intraday.fifteen_minute.trend if intraday.fifteen_minute else "unknown",
            }
        )
    if intelligence is not None:
        features.update(
            {
                "daily_trend": intelligence.technical.trend,
                "daily_rsi": intelligence.technical.rsi,
                "daily_macd_state": intelligence.technical.macd_state,
                "fundamental_match_confidence_pct": intelligence.fundamentals.match_confidence_pct,
                "pe_ratio": intelligence.fundamentals.pe_ratio,
                "revenue_growth_pct": intelligence.fundamentals.revenue_growth_pct,
            }
        )
    if research is not None:
        features.update(
            {
                "research_passed": bool(research.allowed),
                "news_count": len(research.news_headlines),
                "filing_count": len(research.recent_filings),
            }
        )
    if regime is not None:
        features.update(
            {
                "market_regime": regime.name,
                "market_trend": regime.trend,
                "market_volatility": regime.volatility,
                "market_breadth": regime.breadth,
                "benchmark_momentum_pct": regime.benchmark_momentum_pct,
            }
        )
    if quote is not None:
        features.update(
            {
                "quote_available": bool(quote.available),
                "bid": quote.bid,
                "ask": quote.ask,
                "mid": quote.mid,
                "spread_bps": quote.spread_bps,
                "quote_feed": quote.feed,
                "bar_reference_price": float(item.price),
            }
        )
    # SQLite JSON is strict; convert NaN/Inf to null.
    for key, value in list(features.items()):
        if isinstance(value, float) and not math.isfinite(value):
            features[key] = None
    return features



