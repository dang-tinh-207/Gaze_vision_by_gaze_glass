import numpy as np
from scipy.stats import chi2

from .error_metrics import finite_pairs

LEVELS = (0.68, 0.90, 0.95, 0.99)


def mahalanobis2(errors, model):
    e = finite_pairs(errors)
    if model["status"] != "ok" or not len(e):
        return np.array([])
    d = e - model["mean_mm"]
    return np.sum(d * np.linalg.solve(model["cov_mm2"], d.T).T, axis=1)


def coverage(errors, model):
    d2 = mahalanobis2(errors, model)
    return {str(p): float(np.mean(d2 <= chi2.ppf(p, 2))) if len(d2) else None for p in LEVELS}


def fit(errors):
    e = finite_pairs(errors)
    result = {
        "n": len(e),
        "status": "insufficient",
        "mean_mm": e.mean(axis=0) if len(e) else None,
        "cov_mm2": None,
        "ellipses": {},
    }
    if len(e) < 2:
        return result
    cov = np.cov(e.T, ddof=1)
    sd = np.sqrt(np.diag(cov))
    vals, vecs = np.linalg.eigh(cov)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    result.update(
        cov_mm2=cov,
        sd_mm=sd,
        correlation=cov[0, 1] / np.prod(sd) if np.prod(sd) > 0 else None,
        eigenvalues_mm2=vals,
        eigenvectors_columns=vecs,
        orientation_deg=float(np.degrees(np.arctan2(*vecs[::-1, 0])) % 180)
        if not np.isclose(*vals)
        else None,
    )
    if len(e) < 3 or np.linalg.matrix_rank(cov) < 2 or vals[-1] <= 0:
        result["status"] = "singular"
        return result
    result["status"] = "ok"
    for p in LEVELS:
        q = chi2.ppf(p, df=2)
        result["ellipses"][str(p)] = {"chi2": q, "semi_axes_mm": np.sqrt(vals * q)}
    result["train_coverage"] = coverage(e, result)
    return result
