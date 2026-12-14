import sqlite3
import tempfile
import unittest
from pathlib import Path
from datetime import date
from src.storage import connect, add_customers, import_orders
from src.analytics import rfm, inactivity_label, baseline, risk_band, recommendation
from src.model import sigmoid, train, transform, probability, metrics, choose_threshold

CUT = date(2026, 3, 31)


def order(oid='o1', cid='c1', when='2026-03-21', amount=2500, status='completed'):
    return oid, cid, when, amount, status


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.db = connect()
        add_customers(self.db, ['c1'])

    def tearDown(self):
        self.db.close()

    def count(self):
        return self.db.execute('SELECT COUNT(*) FROM Transactions').fetchone()[0]

    def test_valid_order(self):
        self.assertEqual(import_orders(self.db, [order()]), 1)
        self.assertEqual(self.count(), 1)

    def test_empty_batch(self):
        self.assertEqual(import_orders(self.db, []), 0)

    def test_invalid_date(self):
        with self.assertRaises(ValueError):
            import_orders(self.db, [order(when='2026-02-30')])

    def test_noncanonical_date(self):
        with self.assertRaises(ValueError):
            import_orders(self.db, [order(when='20260321')])

    def test_negative_amount(self):
        with self.assertRaises(ValueError):
            import_orders(self.db, [order(amount=-1)])

    def test_fractional_cents(self):
        with self.assertRaises(ValueError):
            import_orders(self.db, [order(amount=2.5)])

    def test_invalid_status(self):
        with self.assertRaises(ValueError):
            import_orders(self.db, [order(status='unknown')])

    def test_missing_id(self):
        with self.assertRaises(ValueError):
            import_orders(self.db, [order(oid='')])

    def test_unknown_customer(self):
        with self.assertRaises(sqlite3.IntegrityError):
            import_orders(self.db, [order(cid='missing')])

    def test_duplicate_atomic_rollback(self):
        import_orders(self.db, [order()])
        with self.assertRaises(sqlite3.IntegrityError):
            import_orders(self.db, [order(oid='new'), order()])
        self.assertEqual(self.count(), 1)

    def test_invalid_batch_no_partial_write(self):
        with self.assertRaises(ValueError):
            import_orders(self.db, [order(), order(oid='new', amount=-1)])
        self.assertEqual(self.count(), 0)

    def test_database_reopen_preserves_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.sqlite'
            db = connect(path)
            add_customers(db, ['c1'])
            import_orders(db, [order()])
            db.close()
            db = connect(path)
            try:
                self.assertEqual(rfm(db, 'c1', CUT), (10, 1, 25.0))
            finally:
                db.close()


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.db = connect()
        add_customers(self.db, ['c1', 'c2'])

    def tearDown(self):
        self.db.close()

    def put(self, *rows):
        import_orders(self.db, rows)

    def test_rfm_known_values(self):
        self.put(order(), order('o2', when='2026-03-26', amount=5000))
        self.assertEqual(rfm(self.db, 'c1', CUT), (5, 2, 75.0))

    def test_observation_start_inclusive(self):
        self.put(order(when='2026-01-01'))
        self.assertEqual(rfm(self.db, 'c1', CUT), (89, 1, 25.0))

    def test_day_before_window_excluded(self):
        self.put(order(when='2025-12-31'))
        self.assertIsNone(rfm(self.db, 'c1', CUT))

    def test_cutoff_inclusive(self):
        self.put(order(when='2026-03-31'))
        self.assertEqual(rfm(self.db, 'c1', CUT)[0], 0)

    def test_future_excluded_from_features(self):
        self.put(order(), order('o2', when='2026-04-01', amount=10000))
        self.assertEqual(rfm(self.db, 'c1', CUT), (10, 1, 25.0))

    def test_cancelled_excluded(self):
        self.put(order(status='cancelled'))
        self.assertIsNone(rfm(self.db, 'c1', CUT))

    def test_customer_isolation(self):
        self.put(order(cid='c2'))
        self.assertIsNone(rfm(self.db, 'c1', CUT))

    def test_no_history(self):
        self.assertIsNone(rfm(self.db, 'c1', CUT))

    def test_inactivity_no_future_orders(self):
        self.put(order(when='2026-03-31'))
        self.assertEqual(inactivity_label(self.db, 'c1', CUT), 1)

    def test_inactivity_first_future_day(self):
        self.put(order(when='2026-04-01'))
        self.assertEqual(inactivity_label(self.db, 'c1', CUT), 0)

    def test_inactivity_day_sixty_inclusive(self):
        self.put(order(when='2026-05-30'))
        self.assertEqual(inactivity_label(self.db, 'c1', CUT), 0)

    def test_inactivity_after_day_sixty(self):
        self.put(order(when='2026-05-31'))
        self.assertEqual(inactivity_label(self.db, 'c1', CUT), 1)

    def test_inactivity_cancelled_future(self):
        self.put(order(when='2026-04-01', status='cancelled'))
        self.assertEqual(inactivity_label(self.db, 'c1', CUT), 1)

    def test_rule_threshold_boundary(self):
        self.assertEqual(baseline((35, 2, 50), 35), 1)
        self.assertEqual(baseline((34, 2, 50), 35), 0)

    def test_risk_threshold_boundary(self):
        self.assertEqual(risk_band(.25, .25), 'High')
        self.assertEqual(risk_band(.249, .25), 'Low')

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            risk_band(1.1, .25)

    def test_recommend_high_frequent(self):
        self.assertEqual(recommendation((70, 4, 100), 'High'), 'Personalized service review')

    def test_recommend_high_infrequent(self):
        self.assertEqual(recommendation((70, 3, 100), 'High'), 'Review engagement and consider follow-up')

    def test_recommend_low(self):
        self.assertEqual(recommendation((1, 8, 100), 'Low'), 'Routine monitoring')

    def test_recommend_insufficient(self):
        self.assertEqual(recommendation(None, 'Low'), 'Insufficient evidence; monitor history')

    def test_recommend_invalid_band(self):
        with self.assertRaises(ValueError):
            recommendation((1, 2, 3), 'Unknown')


class ModelTests(unittest.TestCase):
    def test_sigmoid_midpoint(self):
        self.assertEqual(sigmoid(0), .5)

    def test_sigmoid_extreme_branches(self):
        self.assertEqual(sigmoid(1000), 1)
        self.assertEqual(sigmoid(-1000), 0)

    def test_train_and_predict(self):
        rows = [((1, 5, 100), 0), ((2, 4, 90), 0), ((80, 1, 10), 1), ((75, 2, 20), 1)]
        model = train(rows)
        self.assertLess(probability(rows[0][0], model), .5)
        self.assertGreater(probability(rows[-1][0], model), .5)

    def test_constant_feature_scaling(self):
        model = train([((1, 2, 5), 0), ((80, 2, 5), 1)])
        self.assertEqual(model['scales'][1:], [1.0, 1.0])
        self.assertEqual(transform((1, 2, 5), model)[1:], [0, 0])

    def test_one_class_rejected(self):
        with self.assertRaises(ValueError):
            train([((1, 2, 3), 1)])

    def test_confusion_matrix_and_f1(self):
        result = metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual([result[k] for k in ('tp', 'tn', 'fp', 'fn')], [1, 1, 1, 1])
        self.assertEqual(result['f1'], .5)

    def test_zero_denominator(self):
        self.assertEqual(metrics([0], [0])['f1'], 0)

    def test_validation_threshold(self):
        rows = [((.1,), 0), ((.7,), 1), ((.8,), 1)]
        self.assertEqual(choose_threshold(rows, lambda x: x[0], [.1, .5, .75]), .5)


if __name__ == '__main__':
    unittest.main()
