import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from alpaca.trading.enums import QueryOrderStatus
from market_sessions import day_start
from paper_order_audit import PaperOrderAudit

NOW = datetime(2026, 12, 31, 16, tzinfo=timezone.utc)
START = day_start(NOW)

def row(i, status="filled", qty="0.1", side="buy", prefix="agent86-", submitted=NOW):
    return NS(id=str(i), client_order_id=prefix + str(i), submitted_at=submitted,
              side=side, status=status, filled_qty=qty)

class BrokerAuditTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.audit = PaperOrderAudit(self.client)

    def test_all_statuses_agent_only_and_partial_fills(self):
        self.client.get_orders.return_value = [
            row(1, submitted=START), row(2, "canceled", "0.2", "sell"),
            row(3, "rejected", "0"), row(4, "new", "0"),
            row(5, prefix="manual-"),
        ]
        with patch("builtins.print") as log:
            result = self.audit.check(NOW, 100)
        self.assertEqual(result, dict(orders=4, buy_orders=3, sell_orders=1,
                                     orders_with_fill=2, fully_filled=1,
                                     partial_or_terminal_with_fill=1, rejected=1, canceled=1))
        req = self.client.get_orders.call_args.kwargs["filter"]
        self.assertEqual(req.status, QueryOrderStatus.ALL)
        self.assertEqual(req.limit, 500)
        self.assertEqual(req.after, START-timedelta(microseconds=1))
        self.assertEqual(req.until, NOW+timedelta(microseconds=1))
        self.assertFalse(req.nested)
        self.assertEqual(len(self.client.method_calls), 1)
        self.assertIn("complete=true", log.call_args.args[0])
        self.assertNotIn("agent86-", log.call_args.args[0])

    def test_empty_response_is_verified_zero_and_rate_limited(self):
        self.client.get_orders.return_value = []
        self.assertEqual(self.audit.check(NOW, 1)["orders"], 0)
        self.assertIsNone(self.audit.check(NOW+timedelta(minutes=50), 3001))
        self.assertEqual(self.client.get_orders.call_count, 1)
        self.assertEqual(self.audit.check(NOW+timedelta(hours=1), 3601)["orders"], 0)
        self.assertEqual(self.client.get_orders.call_count, 2)

    def test_saturated_response_is_not_zero(self):
        self.client.get_orders.return_value = [row(i) for i in range(500)]
        with patch("builtins.print") as log:
            self.assertIsNone(self.audit.check(NOW, 1))
        self.assertIn("complete=false", log.call_args.args[0])

    def test_transport_error_never_leaks_secret_or_retries_each_cycle(self):
        self.client.get_orders.side_effect = RuntimeError("private token")
        with patch("builtins.print") as log:
            self.assertIsNone(self.audit.check(NOW, 1))
            self.assertIsNone(self.audit.check(NOW, 10))
        self.assertEqual(self.client.get_orders.call_count, 1)
        self.assertIn("complete=false", log.call_args.args[0])
        self.assertNotIn("private token", log.call_args.args[0])

    def test_bad_records_do_not_claim_complete(self):
        for records in ([row(1), row(1)], [row(2, qty="NaN")],
                        [row(3, submitted=START-timedelta(seconds=1))],
                        [row(4, qty="0")], [row(5, submitted=NOW.replace(tzinfo=None))],
                        [row(6, qty=None)]):
            with self.subTest(records=records):
                self.client.get_orders.return_value = records
                self.assertIsNone(PaperOrderAudit(self.client).check(NOW, 1))
