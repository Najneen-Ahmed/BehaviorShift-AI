"""Independent synthetic cohorts with nonoverlapping 150-day windows."""
from datetime import date, timedelta
from random import Random
from src.storage import add_customers, import_orders
from src.analytics import rfm, inactivity_label
from src.model import sigmoid

COHORTS = [('train', 600, date(2025, 3, 31)),
           ('validation', 400, date(2025, 9, 30)),
           ('test', 500, date(2026, 3, 31))]


def populate(db, seed=2026):
    rng = Random(seed)
    groups = {}
    for group, size, cutoff in COHORTS:
        ids = [f'{group}-{i:04d}' for i in range(size)]
        add_customers(db, ids)
        orders = []
        for cid in ids:
            recency = rng.randint(0, 75)
            frequency = rng.randint(1, 8)
            for j in range(frequency):
                age = recency if j == 0 else rng.randint(recency, 89)
                amount = rng.randint(1200, 15000)
                orders.append((f'{cid}-h{j}', cid,
                               (cutoff-timedelta(days=age)).isoformat(),
                               amount, 'completed'))
            # Synthetic outcomes are stochastic, with an assumed behavioral relationship.
            chance = sigmoid(-0.1 + 0.095*(recency-35) - 0.36*(frequency-4))
            if rng.random() >= chance:
                orders.append((f'{cid}-future', cid,
                               (cutoff+timedelta(days=rng.randint(1, 60))).isoformat(),
                               rng.randint(1200, 15000), 'completed'))
        import_orders(db, orders)
        groups[group] = [(rfm(db, cid, cutoff), inactivity_label(db, cid, cutoff))
                         for cid in ids]
    return groups
