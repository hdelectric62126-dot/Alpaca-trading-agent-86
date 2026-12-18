import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo
import pandas as pd

os.environ.setdefault('APCA_API_KEY_ID', 'test-key')
os.environ.setdefault('APCA_API_SECRET_KEY', 'test-secret')
os.environ.setdefault('PAPER_ONLY', 'true')
os.environ.setdefault('JOURNAL_DB_PATH', tempfile.mktemp(suffix='.db'))
import bot
from market_sessions import ExtendedSession, ExtendedSessionCalendar, asset_eligible, day_start
from execution import PaperExecution
from journal import TradeJournal
from market_data_agent import MarketDataAgent
from advanced_system import AdvancedFeatureStore
from universe import DEFAULT_UNIVERSE, liquid_watchlist

ET = ZoneInfo('America/New_York')
def dt(day, hour, minute=0):
    return datetime(2026,12,day,hour,minute,tzinfo=ET)

def dayrow(day, close=16):
    return NS(date=date(2026,12,day),open=dt(day,9,30).replace(tzinfo=None),close=dt(day,close).replace(tzinfo=None))

class Sessions(unittest.TestCase):
    def test_calendar_sessions_weekend_dst_and_early_close(self):
        broker = Mock(); broker.get_calendar.return_value = [dayrow(18), dayrow(21),dayrow(22),dayrow(24,13)]
        c = ExtendedSessionCalendar(broker)
        self.assertEqual(c.resolve(dt(18,8)).name, 'premarket')
        self.assertIsNone(c.resolve(dt(18,10)))
        self.assertEqual(c.resolve(dt(18,16,5)).name, 'after_hours')
        self.assertIsNone(c.resolve(dt(18,20,1)))
        self.assertIsNone(c.resolve(dt(19,12)))
        self.assertEqual(c.resolve(dt(20,20,1)).trade_date, date(2026,12,21))
        self.assertEqual(c.resolve(dt(21,2)).name,'overnight')
        self.assertIsNone(c.resolve(dt(24,15)))
        self.assertIsNone(c.resolve(dt(24,21)))
    def test_trade_date_cap_spans_midnight(self):
        self.assertEqual(day_start(dt(20,21)),day_start(dt(21,2)))
        self.assertEqual(day_start(dt(21,2)),day_start(dt(21,15)))
        self.assertNotEqual(day_start(dt(21,15)),day_start(dt(21,21)))
    def test_asset_eligibility_and_halt(self):
        overnight = ExtendedSession('overnight',dt(20,20),dt(21,4),date(2026,12,21))
        asset = dict(status='active',tradable=True,fractionable=True,exchange='NYSE',**{'class':'us_equity'})
        self.assertFalse(asset_eligible(asset,overnight))
        self.assertTrue(asset_eligible(dict(asset,overnight_tradable=True,overnight_halted=False),overnight))
        self.assertFalse(asset_eligible(dict(asset,overnight_tradable=True,overnight_halted=True),overnight))
    def test_quote_must_be_fresh_current_session_and_not_indicative(self):
        session=ExtendedSession('overnight',dt(20,20),dt(21,4),date(2026,12,21)); now=dt(21,1)
        q=NS(available=True,feed='boats',timestamp=now-timedelta(seconds=10),spread_bps=5,ask=100.01,bid=100)
        with patch.object(bot,'datetime') as clock:
            clock.now.return_value=now
            self.assertTrue(bot.extended_quote_valid(q,session))
            q.feed='overnight';self.assertFalse(bot.extended_quote_valid(q,session))
            q.feed='boats';q.spread_bps=100;self.assertFalse(bot.extended_quote_valid(q,session))
            q.spread_bps=5;q.timestamp=now-timedelta(minutes=3);self.assertFalse(bot.extended_quote_valid(q,session))
    def test_bars_exclude_prior_session_and_open_bar(self):
        c=Mock(); a=MarketDataAgent(c); session=ExtendedSession('after_hours',dt(18,16),dt(18,20),date(2026,12,18))
        ix=pd.date_range(dt(18,15,50),periods=41,freq='min')
        raw=pd.DataFrame({'open':100.,'high':101.,'low':99.,'close':100.,'volume':100.},index=ix)
        now=dt(18,16,30)
        c.get_stock_bars.return_value=NS(df=raw)
        res=a.fetch(['AMD'],now=now,session=session)
        self.assertEqual(len(res.bars['AMD']),30)
        self.assertEqual(res.bars['AMD'].index[0],pd.Timestamp(dt(18,16)))
        self.assertEqual(res.bars['AMD'].index[-1],pd.Timestamp(dt(18,16,29)))
    def test_large_universe_is_batched_and_dynamic_liquidity(self):
        self.assertGreaterEqual(len(DEFAULT_UNIVERSE),100)
        a=MarketDataAgent(Mock());a.client.get_stock_bars.side_effect=TimeoutError
        result=a.fetch(DEFAULT_UNIVERSE,now=dt(18,12));self.assertEqual(len(result.rejected),len(DEFAULT_UNIVERSE));self.assertGreater(result.request_count,1)
        df=pd.DataFrame({'close':[100.]*30,'volume':[100.]*30})
        self.assertEqual(liquid_watchlist({'A':df,'B':df.assign(volume=1)},['A','B']),['A'])
    def test_regular_and_extended_calibration_are_separated(self):
        j=TradeJournal(':memory:'); store=AdvancedFeatureStore(j.connection)
        start=dt(18,16); session=ExtendedSession('after_hours',start,dt(18,20),date(2026,12,18))
        ids=[]
        for regime in ['range','extended:after_hours:range']:
            ids.append(store.record_opportunity(symbol='AMD',decision='ADVANCED_BLOCK',strategy='momentum',regime=regime,price=100,score=90,probability=.7,expected_value_pct=.2,features={},now=start))
        self.assertNotEqual(*ids)
        end=start+timedelta(minutes=30)
        store.update_counterfactuals({'AMD':101},now=end,price_times={'AMD':end},session=session)
        rows=j.connection.execute('SELECT outcome_30m_verified FROM advanced_opportunities ORDER BY id').fetchall()
        self.assertEqual([r[0] for r in rows],[0,1]);j.close()

class Orders(unittest.TestCase):
    def setUp(self):
        self.j=TradeJournal(':memory:');self.client=Mock();self.e=PaperExecution(self.client,self.j)
        self.client.submit_order.return_value=NS(id='paper-limit',status='new',filled_qty='0')
    def tearDown(self): self.j.close()
    def test_extended_order_is_day_limit_with_explicit_quantity(self):
        self.e.submit('AMD','buy',quantity=.05,limit_price=100,extended_hours=True)
        request=self.client.submit_order.call_args.kwargs['order_data']
        self.assertEqual(request.type.value,'limit');self.assertEqual(request.time_in_force.value,'day');self.assertTrue(request.extended_hours)
        self.assertEqual(self.e.pending()[0]['limit_price'],100)
        self.assertEqual(self.j.connection.execute('SELECT count(*) FROM paper_trades').fetchone()[0],0)
    def test_bad_extended_order_fails_before_submission(self):
        for kwargs in [dict(notional=5,limit_price=100),dict(quantity=.05),dict(quantity=.05,limit_price=-1)]:
            with self.assertRaises(ValueError):self.e.submit('AMD','buy',extended_hours=True,**kwargs)
        self.client.submit_order.assert_not_called();self.assertEqual(len(self.e.pending()),0)
    def test_stale_limits_cancel_only_after_expiry_and_wait_for_broker(self):
        self.e.submit('AMD','buy',quantity=.05,limit_price=100,extended_hours=True)
        self.e.cancel_stale_extended();self.client.cancel_order_by_id.assert_not_called()
        self.e.cancel_stale_extended(datetime.now(timezone.utc)+timedelta(minutes=3))
        self.client.cancel_order_by_id.assert_called_once_with('paper-limit');self.assertEqual(len(self.e.pending()),1)
    def test_extended_buy_uses_limit_path_and_hard_cap(self):
        now=dt(18,17);session=ExtendedSession('after_hours',dt(18,16),dt(18,20),date(2026,12,18))
        q=NS(available=True,feed='iex',timestamp=now,spread_bps=5,ask=100.01,bid=100)
        with patch.object(bot,'datetime') as clock, patch.object(bot,'extended_asset_ok',return_value=True), patch.object(bot,'execution') as exe:
            clock.now.return_value=now;exe.submit.return_value=NS(id='test-paper')
            bot.submit_buy('AMD',100,5,score=80,session=session,quote=q)
            args=exe.submit.call_args.kwargs
            self.assertTrue(args['extended_hours']);self.assertLessEqual(args['quantity']*args['limit_price'],5.0)
            with self.assertRaises(ValueError):bot.submit_buy('AMD',100,6,score=80,session=session,quote=q)
            self.assertEqual(exe.submit.call_count,1)
    def test_extended_buy_is_blocked_when_asset_unverified(self):
        now=dt(18,17);session=ExtendedSession('after_hours',dt(18,16),dt(18,20),date(2026,12,18))
        q=NS(available=True,feed='iex',timestamp=now,spread_bps=5,ask=100.01,bid=100)
        with patch.object(bot,'datetime') as clock, patch.object(bot,'extended_asset_ok',return_value=False), patch.object(bot,'execution') as exe:
            clock.now.return_value=now
            with self.assertRaises(ValueError):bot.submit_buy('AMD',100,5,score=80,session=session,quote=q)
            exe.submit.assert_not_called()
    def test_buy_and_sell_limit_do_not_worsen_quote(self):
        q=NS(ask=100.019,bid=99.991)
        self.assertEqual(bot.extended_limit_price(q,'buy'),100.01)
        self.assertEqual(bot.extended_limit_price(q,'sell'),100.0)

if __name__=='__main__': unittest.main()
