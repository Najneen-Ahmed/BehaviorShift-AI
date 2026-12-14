"""Historical RFM and future-only inactivity label."""
from datetime import timedelta, date


def rfm(db, customer_id, cutoff):
    start = cutoff - timedelta(days=89)
    last, frequency, cents = db.execute(
        '''SELECT MAX(purchase_date), COUNT(*), COALESCE(SUM(amount_cents), 0)
           FROM Transactions WHERE customer_id = ? AND status = 'completed'
           AND purchase_date BETWEEN ? AND ?''',
        (customer_id, start.isoformat(), cutoff.isoformat())
    ).fetchone()
    if last is None:
        return None  # insufficient observation evidence
    recency = (cutoff - date.fromisoformat(last)).days
    return (recency, frequency, cents / 100)


def inactivity_label(db, customer_id, cutoff):
    end = cutoff + timedelta(days=60)
    count = db.execute(
        '''SELECT COUNT(*) FROM Transactions WHERE customer_id = ?
           AND status = 'completed' AND purchase_date > ? AND purchase_date <= ?''',
        (customer_id, cutoff.isoformat(), end.isoformat())
    ).fetchone()[0]
    return int(count == 0)


def baseline(features, threshold=45):
    return int(features[0] >= threshold)


def risk_band(probability, threshold):
    if not 0 <= probability <= 1 or not 0 <= threshold <= 1:
        raise ValueError('Probability and threshold must be in [0, 1]')
    if probability >= threshold:
        return 'High'
    return 'Low'


def recommendation(features, band):
    if features is None:
        return 'Insufficient evidence; monitor history'
    if band == 'High' and features[1] >= 4:
        return 'Personalized service review'
    if band == 'High':
        return 'Review engagement and consider follow-up'
    if band == 'Low':
        return 'Routine monitoring'
    raise ValueError('Invalid risk band')
