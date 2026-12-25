"""Three decoders. Each takes (X_train, y_train, X_test) and returns predictions."""
import numpy as np
from mne.decoding import CSP
from mne.filter import filter_data
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SFREQ = 160.0


def csp_svm(X_train, y_train, X_test, seed=0):
    def band(X):  # mu and beta range, filtered trial by trial
        return filter_data(X.astype(np.float64), SFREQ, 8, 30, method="iir", verbose="ERROR")

    model = make_pipeline(CSP(n_components=6, reg="ledoit_wolf", log=True),
                          StandardScaler(), SVC(C=1.0))
    model.fit(band(X_train), y_train)
    return model.predict(band(X_test))


def bandpower_features(X):
    freqs, psd = welch(X, fs=SFREQ, nperseg=160, axis=-1)
    feats = [np.log(psd[..., (freqs >= lo) & (freqs < hi)].mean(-1) + 1e-20)
             for lo, hi in [(8, 13), (13, 30)]]
    return np.concatenate(feats, axis=1)


def bandpower_svm(X_train, y_train, X_test, seed=0):
    model = make_pipeline(StandardScaler(), SVC(C=1.0))
    model.fit(bandpower_features(X_train), y_train)
    return model.predict(bandpower_features(X_test))


def eegnet(X_train, y_train, X_test, seed=0, epochs=60):
    """Compact EEGNet-style CNN. Fixed epochs, so the test subject never guides training."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def prep(X):  # one scale per trial keeps relative channel amplitudes
        X = X / (X.std(axis=(1, 2), keepdims=True) + 1e-12)
        return torch.tensor(X, dtype=torch.float32).unsqueeze(1)

    n_ch, n_t = X_train.shape[1:]
    F1, D, F2 = 8, 2, 16
    net = nn.Sequential(
        nn.Conv2d(1, F1, (1, 80), padding="same", bias=False), nn.BatchNorm2d(F1),
        nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D),
        nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
        nn.Conv2d(F1 * D, F1 * D, (1, 16), groups=F1 * D, padding="same", bias=False),
        nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2),
        nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.5),
        nn.Flatten(), nn.Linear(F2 * (n_t // 32), 2),
    ).to(device)

    Xt, yt = prep(X_train), torch.tensor(y_train, dtype=torch.long)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(yt)).split(64):
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss_fn(net(Xt[idx].to(device)), yt[idx].to(device)).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(b.to(device)).argmax(1).cpu().numpy()
                               for b in prep(X_test).split(256)])


MODELS = {"csp_svm": csp_svm, "bandpower_svm": bandpower_svm, "eegnet": eegnet}
