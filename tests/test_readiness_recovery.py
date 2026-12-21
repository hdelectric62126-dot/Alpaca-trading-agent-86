import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock
from alpaca.data.enums import DataFeed
from advanced_system import AdvancedDecisionEngine, StrategyVote
from execution import terminal_without_fill
from quote_intelligence import LevelOneQuoteAgent, entry_quote_rejection

NOW = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)

class ReadinessTests(unittest.TestCase):
    def test_partial_quote_response_fallback_only_missing_or_invalid(self):
        client = Mock()
        def request(req):
            if req.feed == DataFeed.SIP:
                return {'AMD': NS(bid_price=99.99, ask_price=100, timestamp=NOW),
                        'NVDA': NS(bid_price=99.99, ask_price=100, timestamp='bad')}
            self.assertEqual(req.symbol_or_symbols, ['NVDA'])
            return {'NVDA': NS(bid_price=100, ask_price=100.01, timestamp=NOW)}
        client.get_stock_latest_quote.side_effect = request
        result = LevelOneQuoteAgent(client).fetch(['AMD','NVDA'], now=NOW)
        self.assertEqual(result['AMD'].feed,'sip')
        self.assertEqual(result['NVDA'].feed,'iex')
        self.assertTrue(result['AMD'].available and result['NVDA'].available)

    def test_quote_expires_after_initial_checks(self):
        client = Mock()
        client.get_stock_latest_quote.return_value = {'AMD': NS(bid_price=99.99, ask_price=100, timestamp=NOW)}
        q = LevelOneQuoteAgent(client).fetch(['AMD'], now=NOW)['AMD']
        kwargs = dict(max_age_seconds=120,max_spread_bps=30,max_dislocation_pct=.01)
        self.assertIsNone(entry_quote_rejection(q,100,now=NOW,**kwargs))
        self.assertIn('fresh',entry_quote_rejection(q,100,now=NOW+timedelta(seconds=121),**kwargs))
        self.assertIn('differs',entry_quote_rejection(q,90,now=NOW,**kwargs))

    def test_terminal_zero_fill_not_buy(self):
        self.assertTrue(terminal_without_fill(NS(status='rejected',filled_qty=0)))
        self.assertTrue(terminal_without_fill(NS(status='canceled',filled_qty='0')))
        self.assertFalse(terminal_without_fill(NS(status='canceled',filled_qty='0.05')))
        self.assertFalse(terminal_without_fill(NS(status='new',filled_qty=0)))

class RecoveryTests(unittest.TestCase):
    def evaluate(self, sample=50, p=.8, expectancy=.3, allow=True, portfolio=True):
        store = Mock()
        store.calibration.side_effect = lambda *a, **kw: (
            dict(sample=sample,probability=p,expectancy_pct=expectancy) if kw.get('since')
            else dict(sample=500,probability=.35,expectancy_pct=-.2))
        store.rolling_trade_health.return_value = dict(negative=True,sample=50)
        store.estimated_round_trip_cost_pct.return_value = .1
        engine=AdvancedDecisionEngine(store,take_profit_pct=.0045,stop_loss_pct=.005,verified_calibration=True)
        engine.ensemble=Mock()
        engine.ensemble.vote.return_value=(StrategyVote('breakout',100,'test'),)
        result=engine.evaluate(dict(quote_feed='iex',ask=100,bar_reference_price=100),
             NS(name='range'),(portfolio,'portfolio blocked',None),
             preferred_strategy='breakout',allow_paper_recovery=allow,now=NOW)
        self.assertTrue(store.calibration.call_args.kwargs['verified_only'])
        return result

    def test_fresh_positive_cohort_can_qualify_bounded_recovery(self):
        result=self.evaluate()
        self.assertTrue(result.allowed and result.recovery_probe)
        self.assertEqual(result.calibration_sample,50)
        self.assertAlmostEqual(result.probability,.8)

    def test_recovery_still_requires_sample_positive_return_and_permissions(self):
        for kwargs in (dict(sample=49),dict(expectancy=.09),dict(p=.5),dict(allow=False),dict(portfolio=False)):
            with self.subTest(kwargs=kwargs):
                result=self.evaluate(**kwargs)
                self.assertFalse(result.allowed or result.recovery_probe)
                self.assertIn('fresh verified=',result.reason)

if __name__ == '__main__':
    unittest.main()
