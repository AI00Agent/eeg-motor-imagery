import mne
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.data import load_subject
from src.models import csp_svm

mne.set_log_level("ERROR")
scores = []
for s in range(1, 11):
    X, y = load_subject(s)
    assert len(y) == 45
    run = np.arange(45) // 15  # 3 runs of 15 trials
    pred = np.empty_like(y)
    for r in range(3):
        pred[run == r] = csp_svm(X[run != r], y[run != r], X[run == r])
    scores.append(balanced_accuracy_score(y, pred))
    print(f"S{s:03d}: {scores[-1]:.3f}")
print(f"mean: {np.mean(scores):.3f}")