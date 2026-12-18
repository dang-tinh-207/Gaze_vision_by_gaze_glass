"""One signed vector per matched fixation. Jitter is a separate sample statistic."""

import numpy as np
import pandas as pd

ERROR = ["error_x_mm", "error_y_mm"]


def finite_pairs(values):
    e = np.asarray(values, float).reshape(-1, 2)
    return e[np.isfinite(e).all(axis=1)]


def radial_stats(values):
    e = finite_pairs(values)
    r = np.linalg.norm(e, axis=1)
    keys = ["mean", "median", "rmse", "p90", "p95", "p99"]
    if not len(r):
        return dict.fromkeys(keys)
    return dict(
        zip(keys, [r.mean(), np.median(r), np.sqrt(np.mean(r * r)), *np.percentile(r, [90, 95, 99])])
    )


def error_stats(values):
    e = finite_pairs(values)
    mean = e.mean(axis=0) if len(e) else (None, None)
    sd = e.std(axis=0, ddof=1) if len(e) > 1 else (None, None)
    return dict(n=len(e), mean_x=mean[0], mean_y=mean[1], sd_x=sd[0], sd_y=sd[1], **radial_stats(e))


def fixation(points, seq, target):
    """Observed sample median, no interpolated samples. Never difference over a gap."""
    points = np.asarray(points, float)
    valid = finite_pairs(points)
    center = np.median(valid, axis=0) if len(valid) else np.full(2, np.nan)
    error = center - np.asarray(target)
    steps = finite_pairs(np.diff(points, axis=0)[np.diff(seq) == 1])
    return {
        "gaze_x_mm": center[0],
        "gaze_y_mm": center[1],
        "error_x_mm": error[0],
        "error_y_mm": error[1],
        "radial_mm": np.linalg.norm(error),
        "step_ss_mm2": np.sum(steps**2),
        "pairs": len(steps),
        "rms_s2s_mm": np.sqrt(np.sum(steps**2) / len(steps)) if len(steps) else None,
    }


def sample_counts(data):
    return {
        "samples": len(data),
        "valid_samples": int(data.valid.sum()),
        "usable_samples": int(data.usable.sum()),
        "mapped_samples": int(data.mapped.sum()),
    }


def aggregate(rows, counts=None):
    """Target counts use assigned intervals. Round and overall counts include transitions."""
    if counts is None:
        counts = {
            k: int(rows[k].sum())
            for k in ("samples", "valid_samples", "usable_samples", "mapped_samples")
        }
    n = counts["samples"]
    pairs = int(rows.pairs.sum())
    matched = int(rows.assigned.sum())
    metrics = dict(
        **counts,
        valid_ratio=counts["valid_samples"] / n if n else None,
        data_loss=1 - counts["valid_samples"] / n if n else None,
        mapping_loss=1 - counts["mapped_samples"] / n if n else None,
        expected=len(rows),
        assigned=matched,
        missing=len(rows) - matched,
        assignment_rate=matched / len(rows) if len(rows) else None,
        pairs=pairs,
        rms_s2s_mm=np.sqrt(rows.step_ss_mm2.sum() / pairs) if pairs else None,
    )
    for unit, cols in [("mm", ERROR), ("deg", ["gv_acc_x_deg", "gv_acc_y_deg"])]:
        metrics.update({key + "_" + unit: value for key, value in error_stats(rows[cols]).items()})
    # Angular RMS as supplied by GV, equal weight per fixation.
    rms = rows.gv_rms_deg.dropna().to_numpy(float)
    metrics["mean_gv_rms_deg"] = rms.mean() if len(rms) else None
    return metrics


def summarize(rows, data, audit, statuses):
    def by_round(sub, samples, fixes):
        return dict(
            **aggregate(sub, sample_counts(samples)),
            detected_fixations=len(fixes),
            unmatched_fixations=int(fixes.target.isna().sum()),
        )

    overall = by_round(rows, data, audit)
    rounds = []
    for rid, group in rows.groupby("round_id"):
        matched = group[group.assigned].sort_values("start_ms")
        rounds.append(
            dict(
                round_id=rid,
                status=statuses[rid],
                order_violation=not matched.target.is_monotonic_increasing,
                **by_round(group, data[data.round_id == rid], audit[audit.round_id == rid]),
            )
        )
    targets = [dict(target=t, **aggregate(g)) for t, g in rows.groupby("target")]
    return overall, pd.DataFrame(rounds), pd.DataFrame(targets)
