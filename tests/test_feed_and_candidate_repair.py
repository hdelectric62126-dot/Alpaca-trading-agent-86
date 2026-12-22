"""Regression coverage for feed isolation, quote starvation and fresh evidence."""
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.common.enums import Sort

from market_data_agent import MarketDataAgent, MarketSnapshot
from quote_intelligence import LevelOneQuoteAgent, prefilter_entry_quotes
from advanced_system import AdvancedFeatureStore, AdvancedOpportunityRouter, RegimeSnapshot, StrategyVote
from journal import TradeJournal
from intraday_intelligence import IntradayContextAgent, build_intraday_report, _resample

NOW = datetime(2026, 12, 22, 18, 30, tzinfo=timezone.utc)


class FeedTests(unittest.TestCase):
    def test_no_repeated_sip_attempt_after_entitlement_failure(self):
        agent = MarketDataAgent(Mock())
        agent.fetch = Mock(return_value=MarketSnapshot(transport_ok=False))
        self.assertEqual(agent.select_feed(['SPY','QQQ'])[0], DataFeed.IEX)
        self.assertEqual(agent.select_feed(['SPY','QQQ'])[0], DataFeed.IEX)
        agent.fetch.assert_called_once()
        self.assertEqual(agent.fetch.call_args.kwargs['feed'], DataFeed.SIP)

    def test_verified_consolidated_feed_preferred_without_subscription_mutation(self):
        agent = MarketDataAgent(Mock())
        agent.fetch = Mock(return_value=MarketSnapshot(bars={'SPY': object(), 'QQQ': object()}))
        self.assertEqual(agent.select_feed(['SPY','QQQ'])[0], DataFeed.SIP)
        agent.record_feed_failure()
        self.assertEqual(agent.select_feed(['SPY','QQQ'])[0], DataFeed.IEX)
        agent.fetch.assert_called_once()

    def test_only_complete_benchmarks_can_select_sip(self):
        agent = MarketDataAgent(Mock())
        agent.fetch = Mock(return_value=MarketSnapshot(bars={'SPY': object()}))
        self.assertEqual(agent.select_feed(['SPY','QQQ'])[0], DataFeed.IEX)

    def test_prefilter_removes_bad_quote_before_top_n_budget(self):
        names = ['BAD', 'MIXED', 'GOOD']
        frame = pd.DataFrame({'open':[99.9]*20, 'close':[100.0]*20, 'high':[100.0]*20})
        opps = [NS(symbol=s, price=100, entry_ready=False, reversal_confirmed=False,
                   signal=NS(score=100-i*10, dip_pct=0, rsi=60, momentum_pct=.003,
                             volume_ratio=1.5, price_vs_vwap_pct=.002)) for i,s in enumerate(names)]
        client = Mock()
        client.get_stock_latest_quote.return_value = {
            'BAD': NS(bid_price=105.99,ask_price=106,timestamp=NOW),
            'MIXED': NS(bid_price=99.99,ask_price=100,timestamp=NOW),
            'GOOD': NS(bid_price=99.99,ask_price=100,timestamp=NOW),
        }
        from dataclasses import replace
        quotes = LevelOneQuoteAgent(client, feed=DataFeed.IEX, fallback_feed=None).fetch(names, now=NOW)
        quotes['MIXED'] = replace(quotes['MIXED'], feed='sip')
        rejected = prefilter_entry_quotes(opps, quotes, now=NOW, max_age_seconds=120,
                    max_spread_bps=30, max_dislocation_pct=.01, expected_feed=DataFeed.IEX)
        self.assertEqual(set(rejected), {'BAD','MIXED'})
        self.assertIn('feed mismatch',rejected['MIXED'])
        router = AdvancedOpportunityRouter(top_n=1)
        router.ensemble.vote = Mock(return_value=(StrategyVote('breakout',95,'test'),))
        regime = RegimeSnapshot('bull_trend','bullish','low',1,.1,.001,2)
        result = router.route(opps,{s:frame for s in names},regime,
                              quality_check=lambda item, strategy: (item.symbol not in rejected, rejected.get(item.symbol,'')))
        self.assertEqual([r.opportunity.symbol for r in result], ['GOOD'])
        client.get_stock_latest_quote.assert_called_once()
        self.assertEqual(client.get_stock_latest_quote.call_args.args[0].feed, DataFeed.IEX)

    def test_recovery_router_uses_same_fresh_verified_cohort_as_final_gate(self):
        store = Mock()
        store.calibration.return_value = {'sample': 12, 'probability': None, 'expectancy_pct': None}
        router = AdvancedOpportunityRouter(calibration_store=store)
        regime = RegimeSnapshot('bull_trend','bullish','low',1,.1,.001,2)
        router.route([],{},regime,recovery_calibration=True,now=NOW)
        self.assertEqual(store.calibration.call_count,6)
        for call in store.calibration.call_args_list:
            self.assertEqual(call.kwargs, {'minimum':50,'verified_only':True,'since':(NOW-timedelta(days=14)).isoformat()})

    def test_counterfactual_cannot_resolve_from_different_feed(self):
        j = TradeJournal(':memory:')
        try:
            store = AdvancedFeatureStore(j.connection)
            row = store.record_opportunity(symbol='AMD',decision='ADVANCED_BLOCK',
                strategy='breakout',regime='bull_trend',price=100,score=90,probability=.6,
                expected_value_pct=.1,features={'bar_feed':'iex'},now=NOW)
            end = NOW+timedelta(minutes=30)
            store.update_counterfactuals({'AMD':105},now=end,price_times={'AMD':end},price_feed='sip')
            self.assertIsNone(j.connection.execute('SELECT outcome_30m_pct FROM advanced_opportunities WHERE id=?',(row,)).fetchone()[0])
            store.update_counterfactuals({'AMD':101},now=end,price_times={'AMD':end},price_feed='iex')
            self.assertAlmostEqual(j.connection.execute('SELECT outcome_30m_pct FROM advanced_opportunities WHERE id=?',(row,)).fetchone()[0],1)
        finally:
            j.close()


def bars(day, price, periods=390):
    idx = pd.date_range(f'2026-12-{day} 09:30', periods=periods, freq='min', tz='America/New_York')
    return pd.DataFrame({'open':price,'close':price,'high':price+.05,'low':price-.05,'volume':100},index=idx)


class IntradayTests(unittest.TestCase):
    def test_vwap_uses_current_session_not_previous_days(self):
        history = pd.concat([bars(21,95),bars(22,100,240)])
        result = build_intraday_report(history)
        self.assertTrue(result.available)
        self.assertAlmostEqual(result.vwap,100)

    def test_partial_higher_timeframe_bar_is_excluded(self):
        frame = bars(22,100,31)
        result = _resample(frame,15)
        self.assertEqual(len(result),2)
        self.assertLessEqual(result.index[-1],frame.index[-1]+pd.Timedelta(minutes=1))

    def test_old_cached_context_cannot_bypass_current_bar_freshness(self):
        frame = pd.concat([bars(21,99),bars(22,100,240)])
        client = Mock()
        client.get_stock_bars.return_value = NS(df=frame.iloc[::-1])
        agent = IntradayContextAgent(client, max_age_seconds=180)
        self.assertTrue(agent.fetch('AMD',now=NOW,feed=DataFeed.IEX).available)
        req = client.get_stock_bars.call_args.args[0]
        self.assertEqual(req.sort,Sort.DESC)
        self.assertEqual(req.feed,DataFeed.IEX)
        self.assertFalse(agent.fetch('AMD',now=NOW+timedelta(minutes=5),feed=DataFeed.IEX).available)
        self.assertEqual(client.get_stock_bars.call_count,2)

    def test_prior_day_data_cannot_qualify_current_session(self):
        client = Mock()
        client.get_stock_bars.return_value = NS(df=bars(21,99))
        result = IntradayContextAgent(client).fetch('AMD',now=NOW)
        self.assertFalse(result.available)
        self.assertIn('no current regular session',result.reason)


if __name__ == '__main__':
    unittest.main()
