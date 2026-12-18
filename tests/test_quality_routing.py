import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock
from advanced_system import AdvancedFeatureStore, AdvancedOpportunityRouter, RegimeSnapshot, AdvancedDecisionEngine
from journal import TradeJournal
from test_advanced_system import bars


class QualityRoutingTests(unittest.TestCase):
    def setUp(self):
        self.journal = TradeJournal(":memory:")
        self.store = AdvancedFeatureStore(self.journal.connection)
        self.regime = RegimeSnapshot("bull_trend", "bullish", "low", 1, .1, .001, 2)
        self.now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self.journal.close()

    def record(self, symbol="AMD", observed=None):
        return self.store.record_opportunity(symbol=symbol, decision="ADVANCED_BLOCK",
            strategy="momentum", regime="bull_trend", price=100, score=100,
            probability=.7, expected_value_pct=.1, features={}, now=observed or self.now,
            dedupe_seconds=0)

    def row(self, ident):
        return self.journal.connection.execute("SELECT * FROM advanced_opportunities WHERE id=?", (ident,)).fetchone()

    def test_quality_filter_falls_back_to_independently_eligible_breakout(self):
        frame = bars()
        item = NS(symbol="AMD", price=float(frame.close.iloc[-1]), entry_ready=False,
                  signal=NS(score=100, dip_pct=0, rsi=60, momentum_pct=.003,
                            volume_ratio=1.5, price_vs_vwap_pct=.002),
                  reversal_confirmed=False)
        store = Mock()
        store.calibration.side_effect = lambda name, regime, **kw: {
            "sample": 60, "probability": .8 if name == "momentum" else .3,
            "expectancy_pct": .5 if name == "momentum" else -.2}
        router = AdvancedOpportunityRouter(calibration_store=store)
        # Construct a breakout-ready final close at or above the previous high.
        frame = frame.copy()
        frame.loc[frame.index[-1], "close"] = float(frame.high.iloc[:-1].max()) + .03
        item.price = float(frame.close.iloc[-1])
        router.ensemble.vote = Mock(return_value=(
            NS(name="momentum", score=100), NS(name="breakout", score=80)))
        routed = router.route([item], {"AMD": frame}, self.regime,
                              quality_check=lambda item, name: (name == "breakout", "resistance"))
        self.assertEqual([r.strategy for r in routed], ["breakout"])
        self.assertIn("momentum: resistance", router.last_quality_rejections["AMD"])

    def test_verifies_only_matching_same_session_horizon(self):
        rowid = self.record()
        end = self.now + timedelta(minutes=31)
        self.store.update_counterfactuals({"AMD": 101.0}, now=end, price_times={"AMD": end})
        row = self.row(rowid)
        self.assertIsNone(row["outcome_5m_pct"])
        self.assertIsNone(row["outcome_15m_pct"])
        self.assertAlmostEqual(row["outcome_30m_pct"], 1)
        self.assertEqual(row["outcome_30m_verified"], 1)
        self.assertEqual(self.store.calibration("momentum", "bull_trend", minimum=1, verified_only=True)["sample"], 1)

    def test_overnight_or_missing_symbol_expires_without_outcomes(self):
        old = self.record(observed=self.now-timedelta(days=1))
        missing = self.record("MISSING", observed=self.now-timedelta(minutes=64))
        self.store.update_counterfactuals({"AMD": 120}, now=self.now, price_times={"AMD": self.now})
        for rowid in (old, missing):
            row = self.row(rowid)
            self.assertIsNone(row["outcome_30m_pct"])
            self.assertIsNotNone(row["resolved_at"])

    def test_stale_or_absent_timestamp_does_not_qualify(self):
        rowid = self.record()
        end = self.now + timedelta(minutes=31)
        self.store.update_counterfactuals({"AMD": 101}, now=end,
                                          price_times={"AMD": end-timedelta(minutes=4)})
        self.assertIsNone(self.row(rowid)["outcome_30m_pct"])
        self.store.update_counterfactuals({"AMD": 101}, now=end, price_times={})
        self.assertIsNone(self.row(rowid)["outcome_30m_pct"])

    def test_legacy_outcomes_excluded_from_production_calibration(self):
        rowid = self.record()
        self.journal.connection.execute("UPDATE advanced_opportunities SET outcome_30m_pct=1 WHERE id=?", (rowid,))
        self.journal.connection.commit()
        self.assertEqual(self.store.calibration("momentum", "bull_trend", minimum=1)["sample"], 1)
        self.assertEqual(self.store.calibration("momentum", "bull_trend", minimum=1, verified_only=True)["sample"], 0)


if __name__ == "__main__":
    unittest.main()
