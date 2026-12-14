"""Standard-library logistic regression and held-out evaluation."""
import math
from statistics import mean, pstdev


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def transform(features, model):
    return [(v - m) / s for v, m, s in
            zip(features, model['means'], model['scales'], strict=True)]


def probability(features, model):
    x = transform(features, model)
    return sigmoid(model['bias'] + sum(w * v for w, v in
                   zip(model['weights'], x, strict=True)))


def train(rows, epochs=500, learning_rate=0.1):
    if not rows or {y for _, y in rows} != {0, 1}:
        raise ValueError('Training requires both classes')
    columns = list(zip(*(x for x, _ in rows), strict=True))
    if len(columns) != 3:
        raise ValueError('Expected three RFM features')
    model = {'means': [mean(c) for c in columns],
             'scales': [pstdev(c) or 1.0 for c in columns],
             'weights': [0.0] * 3, 'bias': 0.0, 'version': 'rfm-logistic-v1'}
    pairs = [(transform(x, model), y) for x, y in rows]
    n = len(rows)
    for _ in range(epochs):
        gradients = [0.0] * 3
        bias_gradient = 0.0
        for x, y in pairs:
            error = sigmoid(model['bias'] + sum(w*v for w, v in
                            zip(model['weights'], x))) - y
            bias_gradient += error
            for j in range(3):
                gradients[j] += error * x[j]
        model['bias'] -= learning_rate * bias_gradient / n
        for j in range(3):
            model['weights'][j] -= learning_rate * gradients[j] / n
    return model


def metrics(actual, predicted):
    pairs = list(zip(actual, predicted, strict=True))
    tp = sum(y == p == 1 for y, p in pairs)
    tn = sum(y == p == 0 for y, p in pairs)
    fp = sum(y == 0 and p == 1 for y, p in pairs)
    fn = sum(y == 1 and p == 0 for y, p in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def choose_threshold(rows, scorer, candidates):
    actual = [y for _, y in rows]
    scores = [scorer(x) for x, _ in rows]
    return max(candidates, key=lambda t: metrics(actual,
               [int(s >= t) for s in scores])['f1'])
