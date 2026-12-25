"""Leave-One-Subject-Out evaluation. Usage: python -m src.run --subjects 10"""
import argparse
from pathlib import Path

import matplotlib
import mne
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from .data import load_dataset
from .models import MODELS


def evaluate(X, y, groups, names, out="results", seed=0):
    out = Path(out)
    out.mkdir(exist_ok=True)
    rows, preds = [], {n: ([], []) for n in names}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        subject = int(groups[test][0])
        for name in names:
            p = MODELS[name](X[train], y[train], X[test], seed=seed)
            preds[name][0].extend(y[test])
            preds[name][1].extend(p)
            rows.append({"subject": subject, "model": name, "n_trials": len(test),
                         "balanced_accuracy": balanced_accuracy_score(y[test], p),
                         "f1_macro": f1_score(y[test], p, average="macro")})
            print(f"held out S{subject:03d} {name}: {rows[-1]['balanced_accuracy']:.3f}")
            pd.DataFrame(rows).to_csv(out / "per_subject.csv", index=False)  # saved as we go

    df = pd.DataFrame(rows)
    summary = df.groupby("model")[["balanced_accuracy", "f1_macro"]].agg(["mean", "std", "min", "max"])
    summary.to_csv(out / "summary.csv")
    print("\n", summary.round(3).T)

    for name, (true, pred) in preds.items():
        ConfusionMatrixDisplay.from_predictions(true, pred, display_labels=["left", "right"])
        plt.title(name)
        plt.savefig(out / f"confusion_{name}.png", dpi=150)
        plt.close()

    wide = df.pivot(index="subject", columns="model", values="balanced_accuracy")
    wide.plot.bar(figsize=(max(8, len(wide) * 0.3), 4))
    plt.axhline(0.5, color="black", linestyle="--")
    plt.ylabel("balanced accuracy")
    plt.tight_layout()
    plt.savefig(out / "per_subject.png", dpi=150)
    plt.close()

    for i, a in enumerate(wide.columns):
        for b in wide.columns[i + 1:]:
            if len(wide) >= 6 and not np.allclose(wide[a], wide[b]):
                print(f"Wilcoxon {a} vs {b}: p={wilcoxon(wide[a], wide[b]).pvalue:.4f} (uncorrected)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=10, help="use subjects 1..N (max 109)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if not 2 <= a.subjects <= 109:
        ap.error("--subjects must be between 2 and 109")
    mne.set_log_level("ERROR")
    X, y, groups = load_dataset(range(1, a.subjects + 1))
    evaluate(X, y, groups, a.models, a.out, a.seed)


if __name__ == "__main__":
    main()
