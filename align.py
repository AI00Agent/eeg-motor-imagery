import mne
import numpy as np

from src.data import load_dataset
from src.run import evaluate


def align(X):
    """Whiten one person's trials by their mean covariance. No labels used."""
    R = np.mean([x @ x.T / x.shape[1] for x in X], axis=0)
    vals, vecs = np.linalg.eigh(R)
    return (vecs @ np.diag(vals ** -0.5) @ vecs.T) @ X


mne.set_log_level("ERROR")
X, y, groups = load_dataset(range(1, 11))
X = X.astype(np.float64)
for s in np.unique(groups):
    X[groups == s] = align(X[groups == s])
evaluate(X, y, groups, ["csp_svm", "bandpower_svm"], "results_aligned")