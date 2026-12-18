import unittest

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..analysis import error_metrics as metrics
from ..analysis.bias_correction import evaluate
from ..analysis.gaussian import coverage, fit, mahalanobis2


class AnalysisTests(unittest.TestCase):
    def test_signed_error(self):
        r = metrics.fixation([[6, 2], [8, 2]], [0, 1], [4, 6])
        self.assertEqual((r["error_x_mm"], r["error_y_mm"], r["radial_mm"]), (3, -4, 5))
        self.assertEqual(r["rms_s2s_mm"], 2)
        values = metrics.error_stats([[3, -4], [0, 0], [np.nan, 1]])
        self.assertEqual(values["n"], 2)
        self.assertEqual(values["mean"], 2.5)
        self.assertAlmostEqual(values["rmse"], np.sqrt(12.5))

    def test_missing_and_gaps(self):
        r = metrics.fixation([[0, 0], [np.nan, np.nan], [3, 4], [6, 8], [9, 12]], [1, 2, 3, 5, 6], [0, 0])
        self.assertEqual(r["pairs"], 1)
        self.assertEqual(r["rms_s2s_mm"], 5)
        self.assertIsNone(metrics.error_stats([[np.nan, 0]])["mean"])
        self.assertIsNone(metrics.fixation([[0, 0]], [1], [1, 1])["rms_s2s_mm"])

    def test_gaussian_full_covariance(self):
        e = np.array([[0, 2], [2, 4], [4, 3], [6, 7]], float)
        model = fit(e)
        np.testing.assert_allclose(model["mean_mm"], [3, 4])
        np.testing.assert_allclose(model["cov_mm2"], [[20 / 3, 14 / 3], [14 / 3, 14 / 3]])
        u = model["eigenvectors_columns"]
        np.testing.assert_allclose(u @ np.diag(model["eigenvalues_mm2"]) @ u.T, model["cov_mm2"])
        self.assertAlmostEqual(model["ellipses"]["0.95"]["chi2"], 5.991464547, places=7)
        major = model["ellipses"]["0.95"]["semi_axes_mm"][0]
        edge = model["mean_mm"] + major * u[:, 0]
        self.assertAlmostEqual(mahalanobis2([edge], model)[0], chi2.ppf(0.95, 2))

    def test_held_out_coverage(self):
        rng = np.random.default_rng(41)
        e = rng.multivariate_normal([1, -2], [[4, -1], [-1, 1]], 40000)
        for p, c in coverage(e[20000:], fit(e[:20000])).items():
            self.assertAlmostEqual(float(p), c, delta=0.015)

    def test_degenerate_gaussian(self):
        self.assertEqual(fit([])["status"], "insufficient")
        self.assertEqual(fit([[2, 1]])["status"], "insufficient")
        model = fit([[1, 1], [2, 2], [3, 3]])
        self.assertEqual(model["status"], "singular")
        self.assertIsNone(coverage([[0, 0]], model)["0.95"])

    def test_split_isolation(self):
        e = pd.DataFrame(
            {
                "round_id": range(1, 11),
                "target": [1] * 10,
                "error_x_mm": [2, 2, 3, 2, 1, 2, 2, 2, 2, 2],
                "error_y_mm": [0, -1, 0, 1, 0, 0, 0, 0, 0, 0],
            }
        )
        train, res = evaluate(e, 7)
        self.assertEqual(res["test_rounds"], [8, 9, 10])
        self.assertEqual(res["overall"]["improvement_pct"]["mean"], 100)
        e.loc[e.round_id > 7, "error_x_mm"] = -1
        again, res = evaluate(e, 7)
        np.testing.assert_equal(train["cov_mm2"], again["cov_mm2"])
        np.testing.assert_equal(train["mean_mm"], again["mean_mm"])
        self.assertEqual(res["overall"]["improvement_pct"]["mean"], -200)
        e.loc[e.round_id == 8, "error_x_mm"] = np.nan
        self.assertEqual(evaluate(e, 7)[1]["overall"]["n"], 2)
        self.assertEqual(evaluate(e.iloc[:7], 7)[1]["status"], "insufficient")

    def test_full_protocol_with_missing_target(self):
        rows = pd.MultiIndex.from_product(
            [range(1, 11), range(1, 10)], names=["round_id", "target"]
        ).to_frame(index=False)
        e = np.random.default_rng(5).normal(size=(90, 2)) + [3, -2]
        rows[metrics.ERROR] = e
        rows.loc[(rows.round_id == 8) & (rows.target == 9), metrics.ERROR] = np.nan
        model, result = evaluate(rows, 7)
        self.assertEqual(model["n"], 63)
        self.assertEqual(result["overall"]["n"], 26)
        self.assertEqual(result["per_target"]["9"]["n"], 2)
        np.testing.assert_allclose(model["mean_mm"], e[:63].mean(axis=0))
        np.testing.assert_allclose(model["cov_mm2"], np.cov(e[:63].T))
        np.testing.assert_allclose(
            result["overall"]["after_mm"]["mean"],
            np.linalg.norm(np.delete(e[63:], 8, axis=0) - model["mean_mm"], axis=1).mean(),
        )
