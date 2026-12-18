"""Fixed chronological split by closed round, never by frame or assignment success."""

from .error_metrics import ERROR, finite_pairs, radial_stats
from .gaussian import coverage, fit


def compare(values, mu):
    e = finite_pairs(values)
    before = radial_stats(e)
    after = radial_stats(e - mu if mu is not None else [])
    improvement = {
        k: 100 * (v - after[k]) / v if v and after[k] is not None else None for k, v in before.items()
    }
    return {"n": len(e), "before_mm": before, "after_mm": after, "improvement_pct": improvement}


def evaluate(rows, train_rounds):
    train = rows[rows.round_id <= train_rounds]
    test = rows[rows.round_id > train_rounds]
    train_ids = sorted(train.round_id.unique().tolist())
    if train_ids != list(range(1, min(train_rounds, rows.round_id.max()) + 1)):
        raise ValueError("Thiếu vòng trong tập train.")
    model = fit(train[ERROR])
    mu = model["mean_mm"]
    model.update(train_rounds=train_ids, train_radial_mm=radial_stats(train[ERROR]))
    result = {
        "status": "ok" if mu is not None and len(finite_pairs(test[ERROR])) else "insufficient",
        "train_rounds": train_ids,
        "test_rounds": sorted(test.round_id.unique().tolist()),
        "bias_mm": mu,
        "overall": compare(test[ERROR], mu),
        "per_target": {str(t): compare(g[ERROR], mu) for t, g in test.groupby("target")},
        "test_coverage": coverage(test[ERROR], model),
    }
    return model, result
