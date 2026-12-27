"""Reproduce comparisons on two small, seeded synthetic datasets."""
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression as RefLinear
from sklearn.linear_model import LogisticRegression as RefLogistic
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.neighbors import KNeighborsClassifier

from models import KNN, LinearRegression, LogisticRegression

ROOT = Path(__file__).resolve().parent


def data():
    rng = np.random.default_rng(408)
    x = rng.normal(size=(500, 3))
    score = x @ np.array([1.6, -0.8, 0.5]) + 0.3
    continuous = score + rng.normal(0, 0.25, len(x))
    binary = (rng.random(len(x)) < 1 / (1 + np.exp(-score))).astype(int)
    return x, continuous, binary


def run():
    x, y, labels = data()
    rows = []
    curves = {}
    experiments = [
        ("KNN", KNN(5), KNeighborsClassifier(n_neighbors=5), labels),
        ("Linear", LinearRegression(steps=200), RefLinear(), y),
        ("Logistic", LogisticRegression(steps=1800),
         RefLogistic(C=1e9, max_iter=3000, tol=1e-10), labels),
    ]
    for name, model, reference, target in experiments:
        a = model.fit(x[:400], target[:400]).predict(x[400:])
        b = reference.fit(x[:400], target[:400]).predict(x[400:])
        actual = target[400:]
        metric = mean_absolute_error if name == "Linear" else accuracy_score
        row = [name, metric.__name__, round(float(metric(actual, a)), 6),
               round(float(metric(actual, b)), 6), round(float(np.mean(np.abs(a-b))), 8)]
        rows.append(row)
        print(*row)
        if hasattr(model, "losses"):
            curves[name] = model.losses
    with (ROOT / "metrics.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["algorithm", "metric", "numpy", "sklearn", "mean_abs_prediction_gap"])
        w.writerows(rows)
    return curves


def plot(curves):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    titles = ["Linear regression    /    half MSE", "Logistic regression    /    log loss"]
    for ax, (name, losses), title, color in zip(
            axes, curves.items(), titles, ["#34598D", "#087D72"]):
        ax.plot(np.arange(1, 201), losses[:200], color=color, lw=2.5)
        ax.set_title(title, loc="left", pad=14, weight="bold", fontsize=11, color="#18324B")
        ax.set_xlabel("Training step")
        ax.set_xlim(1, 200)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DDE6EE")
        ax.tick_params(length=0, pad=6)
    fig.savefig(ROOT / "loss.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(run())
