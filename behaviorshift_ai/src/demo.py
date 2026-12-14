"""Run the reproducible experiment and print the actual held-out metrics."""
import json
from pathlib import Path
from data.synthetic import populate, COHORTS
from src.analytics import rfm, baseline, risk_band, recommendation
from src.model import train, probability, choose_threshold, metrics
from src.storage import connect


def main():
    db = connect()
    sets = populate(db)
    model = train(sets['train'])
    threshold = choose_threshold(sets['validation'], lambda x: probability(x, model),
                                 [i/20 for i in range(2, 19)])
    rule_cutoff = choose_threshold(sets['validation'], lambda x: x[0], range(20, 71, 5))
    model['threshold'] = threshold
    model['baseline_recency_days'] = rule_cutoff
    test = sets['test']
    actual = [y for _, y in test]
    print('BehaviorShift AI | synthetic analytics demonstration')
    for name, size, cutoff in COHORTS:
        print(f'{name:10} {size:3} customers | cutoff {cutoff} | inactive {sum(y for _, y in sets[name])}')
    print(f'Total customers: {db.execute("SELECT COUNT(*) FROM Customers").fetchone()[0]}')
    print(f'Validation-selected thresholds: rule {rule_cutoff} days; logistic {threshold:.2f}')
    for name, pred in [('Baseline', [baseline(x, rule_cutoff) for x, _ in test]),
                       ('Logistic', [int(probability(x, model) >= threshold) for x, _ in test])]:
        m = metrics(actual, pred)
        print(f'{name:8} TP={m["tp"]} TN={m["tn"]} FP={m["fp"]} FN={m["fn"]}')
        print(f'         precision={m["precision"]:.3f} recall={m["recall"]:.3f} F1={m["f1"]:.3f}')
    for i in (0, 1, 2):
        cid = f'test-{i:04d}'
        x = rfm(db, cid, COHORTS[-1][2])
        p = probability(x, model)
        band = risk_band(p, threshold)
        print(f'{cid}: R={x[0]} F={x[1]} M={x[2]:.2f}; p={p:.3f}; {band}')
        print(f'  Suggested action: {recommendation(x, band)}')
    Path('evidence').mkdir(exist_ok=True)
    Path('evidence/model.json').write_text(json.dumps(model, indent=2) + '\n')
    db.close()


if __name__ == '__main__':
    main()
