"""Headless, vector PDF and print-resolution PNG. No synthetic observations."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats

from ..analysis.error_metrics import ERROR, finite_pairs
from ..analysis.gaussian import LEVELS, mahalanobis2

BLUE, ORANGE, DARK = "#175987", "#b94710", "#1d2939"


def save(folder, name, fig):
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def empty(ax):
    ax.text(0.5, 0.5, "Insufficient observations", ha="center", transform=ax.transAxes)


def spatial(ax, title, label="Error"):
    ax.set(title=title, xlabel=f"{label} X (mm)", ylabel=f"{label} Y (mm)")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.margins(0.15)


@plt.rc_context(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlepad": 12,
        "font.size": 10,
        "legend.frameon": False,
        "figure.figsize": (6.5, 5.2),
    }
)
def plot_all(folder, rows, model, result):
    folder.mkdir()
    targets = rows.groupby("target")[["target_x_mm", "target_y_mm"]].first()
    x, y = targets.to_numpy().T
    for field in [False, True]:
        fig, ax = plt.subplots()
        ax.scatter(x, y, marker="+", s=120, c=DARK, label="Target")
        for i, (tx, ty) in targets.iterrows():
            ax.annotate(str(i), (tx, ty), xytext=(5, 6), textcoords="offset points")
        if field:
            means = rows.groupby("target")[ERROR].mean()
            mask = means.notna().all(axis=1).to_numpy()
            if mask.any():
                ax.quiver(
                    x[mask],
                    y[mask],
                    *means.to_numpy()[mask].T,
                    angles="xy",
                    scale_units="xy",
                    scale=1,
                    width=0.005,
                    color=ORANGE,
                    label="Mean signed error",
                )
            else:
                empty(ax)
        else:
            ax.scatter(rows.gaze_x_mm, rows.gaze_y_mm, c=BLUE, alpha=0.6, s=18, label="Fixation median")
        spatial(ax, "Spatial bias" if field else "Observed fixation centers", "Poster")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
        save(folder, "02_vectors" if field else "01_fixations", fig)

    train = rows[rows.round_id.isin(model["train_rounds"])]
    test = rows[rows.round_id.isin(result["test_rounds"])]
    a, b = finite_pairs(train[ERROR]), finite_pairs(test[ERROR])
    mu = model["mean_mm"]
    fig, ax = plt.subplots()
    ax.scatter(*a.T, color=BLUE, s=15, alpha=0.65, label=f"Train (n={len(a)})")
    ax.scatter(*b.T, color=ORANGE, marker="x", label=f"Test (n={len(b)})")
    for i, (p, ellipse) in enumerate(model["ellipses"].items()):
        width, height = 2 * ellipse["semi_axes_mm"]
        ax.add_patch(
            Ellipse(
                mu,
                width,
                height,
                angle=model["orientation_deg"] or 0,
                fill=False,
                color=plt.cm.viridis(0.16 + i * 0.2),
                label=f"{float(p):.0%}",
            )
        )
    if len(a):
        ax.scatter(*mu, marker="+", s=100, c=DARK, label="Train mean")
    spatial(ax, "Prediction ellipses fitted on train rounds")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(folder, "03_ellipses", fig)

    fig, ax = plt.subplots()
    if model["status"] == "ok":
        sx, sy = 3.5 * model["sd_mm"]
        grid = np.mgrid[-sx:sx:180j, -sy:sy:180j].transpose(1, 2, 0) + mu
        density = stats.multivariate_normal(mu, model["cov_mm2"]).pdf(grid)
        im = ax.contourf(grid[:, :, 0], grid[:, :, 1], density, levels=30, cmap="viridis")
        fig.colorbar(im, ax=ax, label="Density (mm⁻²)")
    else:
        empty(ax)
    spatial(ax, "Fitted Gaussian density · train")
    save(folder, "04_density", fig)

    fig, axs = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for i, axis in enumerate("XY"):
        top, bottom = axs[:, i]
        if len(a) > 1 and model["sd_mm"][i] > 0:
            v = a[:, i]
            top.hist(v, bins="auto", density=True, color=BLUE, alpha=0.6)
            xs = np.linspace(v.min(), v.max(), 200)
            top.plot(xs, stats.norm.pdf(xs, mu[i], model["sd_mm"][i]), color=ORANGE)
            stats.probplot(v, plot=bottom)
        else:
            empty(top)
            empty(bottom)
        top.set(xlabel=f"Error {axis} (mm)", ylabel="Density (mm⁻¹)", title=f"Train · {axis}")
        bottom.set(title=f"Normal Q–Q · {axis}", ylabel="Observed (mm)", xlabel="Normal quantile")
    save(folder, "05_marginals", fig)

    fig, ax = plt.subplots()
    if len(b) and mu is not None:
        r, rc = np.linalg.norm(b, axis=1), np.linalg.norm(b - mu, axis=1)
        ax.plot([0, 1], np.array([r, rc]), color=BLUE, alpha=0.3, marker="o", ms=3)
        ax.plot([0, 1], [r.mean(), rc.mean()], color=ORANGE, marker="o", lw=2, label="Mean")
        ax.legend()
    else:
        empty(ax)
    ax.set(
        xticks=[0, 1],
        xticklabels=["Original", "Corrected"],
        ylabel="Radial error (mm)",
        title=f"Paired fixations · test (n={len(b)})",
        xlim=(-0.3, 1.3),
    )
    save(folder, "06_paired", fig)

    fig, ax = plt.subplots()
    if len(b) and mu is not None:
        for i, key in enumerate(["before_mm", "after_mm"]):
            values = [result["per_target"][str(t)][key]["mean"] for t in targets.index]
            ax.bar(
                targets.index.to_numpy() + 0.36 * (i - 0.5),
                np.asarray(values, float),
                0.36,
                color=[BLUE, ORANGE][i],
                label=["Original", "Corrected"][i],
            )
        ax.legend()
    else:
        empty(ax)
    ax.set(
        xticks=targets.index, xlabel="Target ID", ylabel="Mean radial error (mm)", title="Test by target"
    )
    save(folder, "07_targets", fig)

    fig, (ax, hist) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color=DARK, label="Nominal")
    for e, label, c in [(a, "Train", BLUE), (b, "Test", ORANGE)]:
        d = mahalanobis2(e, model)
        if not len(d):
            continue
        ax.plot(LEVELS, [np.mean(d <= stats.chi2.ppf(p, 2)) for p in LEVELS], "o-", c=c, label=label)
        hist.step(np.sort(d), np.arange(1, len(d) + 1) / len(d), where="post", color=c, label=label)
    z = np.linspace(0, max(12, hist.get_xlim()[1]), 500)
    hist.plot(z, stats.chi2.cdf(z, 2), "--", color=DARK, label="χ² (df=2)")
    ax.set(xlabel="Nominal probability", ylabel="Observed fraction", title="Prediction coverage")
    hist.set(
        xlabel="Squared Mahalanobis distance", ylabel="Cumulative fraction", title="Distribution check"
    )
    for panel in (ax, hist):
        panel.legend()
        if len(panel.lines) == 1:
            empty(panel)
    save(folder, "08_coverage", fig)
