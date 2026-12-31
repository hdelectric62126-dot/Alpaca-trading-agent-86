"""Regression tests for the observed premarket scan and weekday lab stalls."""
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from alpaca.data.enums import DataFeed

os.environ.setdefault("APCA_API_KEY_ID", "test-key")
os.environ.setdefault("APCA_API_SECRET_KEY", "test-secret")
os.environ.setdefault("PAPER_ONLY", "true")
os.environ.setdefault("JOURNAL_DB_PATH", tempfile.mktemp(suffix=".db"))

import bot
from market_data_agent import MarketDataAgent, MarketSnapshot

NOW = datetime(2026, 12, 30, 21, 5, tzinfo=timezone.utc)


class ExtendedProbeTests(unittest.TestCase):
    def setUp(self):
        self.agent = MarketDataAgent(Mock())
        self.agent.fetch = Mock()
        self.symbols = ["AMD", "SPY", "QQQ", "TSLA"]
        self.session = NS(name="after_hours")

    def test_missing_benchmark_skips_nonheld_universe_but_retains_held_data(self):
        held = object()
        self.agent.fetch.return_value = MarketSnapshot(
            bars={"AMD": held, "QQQ": object()}, rejected={"SPY": "missing"},
            request_count=1)
        result = self.agent.fetch_for_cycle(
            self.symbols, benchmarks=["SPY", "QQQ"], held_symbols=["AMD"],
            now=NOW, session=self.session)
        self.agent.fetch.assert_called_once_with(
            ["AMD", "SPY", "QQQ"], held_symbols=["AMD"], now=NOW,
            session=self.session, feed=DataFeed.IEX)
        self.assertIs(result.bars["AMD"], held)
        self.assertEqual(result.skipped, ("TSLA",))
        self.assertEqual(result.request_count, 1)

    def test_incomplete_overnight_probe_does_not_expand_on_single_benchmark(self):
        self.agent.fetch.return_value = MarketSnapshot(bars={"SPY": object()}, request_count=1)
        result = self.agent.fetch_for_cycle(
            self.symbols, benchmarks=["SPY", "QQQ"],
            now=NOW, session=NS(name="overnight"), feed=DataFeed.BOATS)
        self.assertEqual(result.skipped, ("AMD", "TSLA"))
        self.assertEqual(self.agent.fetch.call_count, 1)

    def test_failed_probe_never_expands_even_if_some_prices_return(self):
        self.agent.fetch.return_value = MarketSnapshot(
            bars={"SPY": object(), "QQQ": object()}, transport_ok=False)
        result = self.agent.fetch_for_cycle(
            self.symbols, benchmarks=["SPY", "QQQ"], now=NOW, session=self.session)
        self.assertFalse(result.transport_ok)
        self.assertEqual(self.agent.fetch.call_count, 1)

    def test_complete_probe_expands_and_counts_both_requests(self):
        self.agent.fetch.side_effect = [
            MarketSnapshot(bars={"SPY": object(), "QQQ": object()}, request_count=1),
            MarketSnapshot(bars={s: object() for s in self.symbols}, request_count=5)]
        result = self.agent.fetch_for_cycle(
            self.symbols, benchmarks=["SPY", "QQQ"], now=NOW, session=self.session)
        self.assertEqual(self.agent.fetch.call_count, 2)
        self.assertEqual(result.request_count, 6)
        self.assertEqual(result.skipped, ())
        self.assertEqual(set(result.bars), set(self.symbols))

    def test_regular_session_not_impeded(self):
        self.agent.fetch.return_value = MarketSnapshot(request_count=5)
        result = self.agent.fetch_for_cycle(
            self.symbols, benchmarks=["SPY", "QQQ"], now=NOW)
        self.agent.fetch.assert_called_once()
        self.assertEqual(result.request_count, 5)


class WeekdayLabTests(unittest.TestCase):
    def test_runs_once_per_eastern_date_not_utc_midnight(self):
        with patch.object(bot, "_last_challenger_day", None), \
             patch.object(bot, "_last_challenger_attempt", None), \
             patch.object(bot, "_clock_degraded", False), \
             patch.object(bot, "ADVANCED_SYSTEM_ENABLED", True), \
             patch.object(bot.research_lab, "run", return_value={}) as run, \
             patch.object(bot.ChampionChallengerLab, "log_summary"):
            self.assertTrue(bot.run_challenger_lab_once(NOW))
            self.assertFalse(bot.run_challenger_lab_once(NOW+timedelta(hours=4)))
            self.assertTrue(bot.run_challenger_lab_once(NOW+timedelta(days=1)))
            self.assertEqual(run.call_count, 2)

    def test_failed_lab_retries_without_runtime_failure(self):
        with patch.object(bot, "_last_challenger_day", None), \
             patch.object(bot, "_last_challenger_attempt", None), \
             patch.object(bot, "_clock_degraded", False), \
             patch.object(bot, "ADVANCED_SYSTEM_ENABLED", True), \
             patch.object(bot.research_lab, "run", side_effect=[RuntimeError(), {}]) as run, \
             patch.object(bot.ChampionChallengerLab, "log_summary"):
            self.assertFalse(bot.run_challenger_lab_once(NOW))
            self.assertFalse(bot.run_challenger_lab_once(NOW+timedelta(minutes=1)))
            self.assertTrue(bot.run_challenger_lab_once(NOW+timedelta(minutes=15)))
            self.assertEqual(run.call_count, 2)

    def test_unverified_clock_does_not_run_lab(self):
        with patch.object(bot, "_clock_degraded", True), \
             patch.object(bot.research_lab, "run") as run:
            self.assertFalse(bot.run_challenger_lab_once(NOW))
            run.assert_not_called()

    def test_missing_afterhours_data_runs_lab_but_not_order(self):
        session = NS(name="after_hours", trade_date=NOW.date(),
                     end=NOW+timedelta(hours=1), prefix="extended:after_hours:")
        with patch.object(bot, "_clock_degraded", False), \
             patch.object(bot, "EXTENDED_HOURS_ENABLED", True), \
             patch.object(bot, "ADVANCED_SYSTEM_ENABLED", True), \
             patch.object(bot, "guardian") as guardian, \
             patch.object(bot, "market_is_open", return_value=False), \
             patch.object(bot.session_calendar, "resolve", return_value=session), \
             patch.object(bot, "positions", return_value={}), \
             patch.object(bot, "open_orders", return_value=[]), \
             patch.object(bot.execution, "reconcile", return_value=True), \
             patch.object(bot.execution, "cancel_stale_extended"), \
             patch.object(bot.execution, "pending", return_value=[]), \
             patch.object(bot.market_data_agent, "select_feed", return_value=(DataFeed.IEX, "test")), \
             patch.object(bot.market_data_agent, "fetch_for_cycle", return_value=MarketSnapshot(skipped=("AMD",))), \
             patch.object(bot.advanced_store, "update_counterfactuals", return_value=0), \
             patch.object(bot, "manage_positions", return_value=True) as exits, \
             patch.object(bot, "account_daily_pnl", return_value=0), \
             patch.object(bot, "run_challenger_lab_once") as lab, \
             patch.object(bot, "submit_buy") as buy:
            guardian.entry_allowed.return_value=True
            self.assertTrue(bot.run_cycle())
            exits.assert_called_once()
            lab.assert_called_once()
            buy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
