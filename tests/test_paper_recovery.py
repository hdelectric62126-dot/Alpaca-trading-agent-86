"""Regression coverage for the permanently locked paper-loss gate."""
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock

from advanced_system import AdvancedDecisionEngine, AdvancedFeatureStore, AdvancedOpportunityRouter, RegimeSnapshot
from execution import PaperExecution
from journal import TradeJournal
from test_advanced_system import bars


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.journal = TradeJournal(":memory:")
        self.store = AdvancedFeatureStore(self.journal.connection)
        self.now = datetime(2026, 12, 18, 14, 0, tzinfo=timezone.utc)
        self.regime = RegimeSnapshot("bull_trend", "bullish", "low", 1.0, 0.1, 0.0005, 2)
        self.engine = AdvancedDecisionEngine(self.store, take_profit_pct=0.0045,
                                             stop_loss_pct=0.005, verified_calibration=True)
        self.features = {
            "signal_score": 100, "dip_pct": 0.005, "rsi": 40,
            "momentum_pct": 0.004, "relative_volume": 1.6,
            "price_vs_vwap_pct": 0.003, "intraday_alignment": "bullish",
            "daily_trend": "uptrend", "latest_green": True,
            "room_to_resistance_pct": 0.2, "research_passed": True,
            "news_count": 2, "filing_count": 1,
            "quote_feed": "iex", "ask": 100.02, "bar_reference_price": 100.0,
        }
        for i in range(50):
            stamp = (self.now - timedelta(days=45, minutes=i)).isoformat()
            self.journal.record_trade(symbol="OLD", score=80, quantity=1, entry_price=100,
                                      exit_price=99, realized_pnl=-1,
                                      status="CLOSED", opened_at=stamp, closed_at=stamp)

    def tearDown(self):
        self.journal.close()

    def sample(self, count, outcome, strategy="momentum", age_days=1, verified=True):
        for i in range(count):
            row_id = self.store.record_opportunity(
                symbol=f"{strategy}{i}", decision="ADVANCED_BLOCK",
                strategy=strategy, regime=self.regime.name,
                price=100, score=100, probability=0.8, expected_value_pct=0.2,
                features=self.features, now=self.now - timedelta(days=age_days, minutes=i),
                dedupe_seconds=0)
            self.journal.connection.execute(
                "UPDATE advanced_opportunities SET outcome_30m_pct=?, outcome_30m_verified=? WHERE id=?",
                (outcome, int(verified), row_id))
        self.journal.connection.commit()

    def decision(self, recovery=True, portfolio=True):
        return self.engine.evaluate(
            self.features, self.regime, (portfolio, "portfolio check", None),
            preferred_strategy="momentum", allow_paper_recovery=recovery, now=self.now)

    def test_historical_loss_blocks_normal_entries_even_with_positive_evidence(self):
        self.sample(50, 0.6)
        result = self.decision(recovery=False)
        self.assertFalse(result.allowed)
        self.assertFalse(result.recovery_probe)

    def test_fresh_positive_evidence_allows_only_labeled_recovery(self):
        self.sample(50, 0.6)
        result = self.decision()
        self.assertTrue(result.allowed, result.reason)
        self.assertTrue(result.recovery_probe)
        self.assertGreater(result.expected_value_pct, 0)
        self.assertTrue(self.store.rolling_trade_health()["negative"])

    def test_production_recovery_requires_timestamp_verified_observations(self):
        self.sample(50, 0.6, verified=False)
        self.assertFalse(self.decision().allowed)
        self.journal.connection.execute(
            "UPDATE advanced_opportunities SET outcome_30m_verified=1")
        self.journal.connection.commit()
        self.assertTrue(self.decision().recovery_probe)

    def test_recent_verified_cohort_can_recover_despite_old_negative_calibration(self):
        self.sample(200, -0.6, age_days=30)
        self.sample(50, 0.6)
        self.assertLess(self.store.calibration("momentum", self.regime.name, verified_only=True)["expectancy_pct"], 0)
        result = self.decision()
        self.assertTrue(result.allowed and result.recovery_probe, result.reason)
        self.assertEqual(result.calibration_sample, 50)
        self.assertFalse(self.decision(recovery=False).allowed)

    def test_stale_or_insufficient_sample_cannot_unlock(self):
        self.sample(70, 0.6, age_days=30)
        self.sample(49, 0.6)
        result = self.decision()
        self.assertFalse(result.allowed)
        self.assertFalse(result.recovery_probe)

    def test_negative_calibration_cannot_unlock(self):
        self.sample(50, -0.5)
        self.assertFalse(self.decision().allowed)

    def test_portfolio_or_quote_cost_failure_cannot_unlock(self):
        self.sample(50, 0.6)
        self.assertFalse(self.decision(portfolio=False).allowed)
        self.features["ask"] = 100.45
        self.assertFalse(self.decision().allowed)

    def test_recovery_order_attempt_cap_survives_execution_recreation(self):
        self.sample(50, 0.6)
        self.assertTrue(self.decision().recovery_probe)
        now = datetime.now(timezone.utc)
        client = Mock()
        client.submit_order.return_value = NS(id="paper-probe", status="filled",
                                             filled_qty="0.05", filled_avg_price="100.02",
                                             filled_at=now)
        execution = PaperExecution(client, self.journal)
        self.assertIsNone(execution.entry_block("AMD", daily_entries=1))
        execution.submit("AMD", "buy", score=100, notional=5,
                         reference_price=100.02, rationale="paper_recovery_probe=true")
        self.assertEqual(client.submit_order.call_count, 1)
        recreated = PaperExecution(client, self.journal)
        self.assertIn("cap", recreated.entry_block("TSM", daily_entries=1))
        row = self.journal.connection.execute(
            "SELECT * FROM paper_trades WHERE fill_verified=1 AND symbol='AMD'").fetchone()
        self.assertIsNotNone(row)

    def test_router_prefers_calibrated_alternative_over_losing_breakout(self):
        self.sample(50, -0.5, strategy="breakout")
        self.sample(50, 0.6, strategy="momentum")
        frame = bars()
        item = NS(symbol="AMD", price=float(frame["close"].iloc[-1]),
                  signal=NS(score=100, dip_pct=0.0, rsi=60, momentum_pct=0.003,
                            volume_ratio=1.5, price_vs_vwap_pct=0.002),
                  entry_ready=False, reversal_confirmed=False)
        router = AdvancedOpportunityRouter(calibration_store=self.store)
        routed = router.route([item], {"AMD": frame}, self.regime)
        self.assertEqual(len(routed), 1)
        self.assertEqual(routed[0].strategy, "momentum")


if __name__ == "__main__":
    unittest.main()
