"""Unified forecaster interface for baselines and Deep Learning models.

Every forecaster is fitted on a boolean training mask (already purged) and predicts the
forward log return for any rows. Scalers are fitted on the training rows only.
"""
from __future__ import annotations

import copy
import io
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from src.common import set_seed
from src.models.nets import make_net

torch.set_num_threads(max(1, torch.get_num_threads()))

DEFAULT_HP = {
    "ridge": {"alpha": 10.0},
    "gbm": {"n_estimators": 300, "learning_rate": 0.02, "num_leaves": 15,
            "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.8},
    "deep": {"window": 40, "units": 32, "layers": 1, "dropout": 0.2, "lr": 1e-3,
             "batch_size": 128, "loss": "huber", "weight_decay": 1e-4},
}


class Scaler:
    """Standardise with training mean/std, then clip to +-5 sd (robust to outliers)."""

    def fit(self, a: np.ndarray):
        self.mu = a.mean(0)
        self.sd = a.std(0) + 1e-12
        return self

    def transform(self, a: np.ndarray) -> np.ndarray:
        return np.clip((a - self.mu) / self.sd, -5, 5)


class Forecaster:
    def __init__(self, kind: str, horizon: int, hp: dict | None = None, seed: int = 0,
                 max_epochs: int = 60, patience: int = 6):
        self.kind, self.horizon, self.seed = kind, horizon, seed
        base = DEFAULT_HP["deep"] if self.is_deep else DEFAULT_HP.get(kind, {})
        self.hp = {**base, **(hp or {})}
        self.max_epochs, self.patience = max_epochs, patience
        self.features: list[str] = []
        self.train_end: str | None = None

    @property
    def is_deep(self) -> bool:
        return self.kind in ("lstm", "gru", "cnn", "cnn_lstm")

    # ------------------------------------------------------------------ fitting
    def fit(self, X: pd.DataFrame, y: pd.Series, train: pd.Series | np.ndarray) -> "Forecaster":
        set_seed(self.seed)
        train = np.asarray(train, bool)
        self.features = list(X.columns)
        self.train_end = str(X.index[train].max().date())
        A = X.to_numpy(np.float64)
        yv = y.to_numpy(np.float64)
        self.xs = Scaler().fit(A[train])
        self.ysd = float(np.nanstd(yv[train])) + 1e-12
        if self.kind == "naive":
            return self
        if self.kind == "ridge":
            self.model = Ridge(alpha=self.hp["alpha"]).fit(self.xs.transform(A[train]), yv[train] / self.ysd)
            return self
        if self.kind == "gbm":
            from lightgbm import LGBMRegressor

            self.model = LGBMRegressor(**self.hp, subsample_freq=1, random_state=self.seed,
                                       verbose=-1, n_jobs=4)
            self.model.fit(self.xs.transform(A[train]), yv[train] / self.ysd)
            return self
        self._fit_deep(self.xs.transform(A), yv / self.ysd, np.where(train)[0])
        return self

    def _windows(self, Z: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        W = self.hp["window"]
        idx = rows[:, None] + np.arange(-W + 1, 1)[None, :]
        return torch.tensor(Z[np.clip(idx, 0, None)], dtype=torch.float32)

    def _fit_deep(self, Z: np.ndarray, ys: np.ndarray, rows: np.ndarray) -> None:
        W, h = self.hp["window"], self.horizon
        rows = rows[rows >= W - 1]
        n_val = max(100, int(0.15 * len(rows)))
        va = rows[-n_val:]
        tr = rows[: -n_val - (h + 1)]          # purge gap between inner train and early-stop set
        g = torch.Generator().manual_seed(self.seed)
        net = make_net(self.kind, Z.shape[1], self.hp)
        opt = torch.optim.AdamW(net.parameters(), lr=self.hp["lr"], weight_decay=self.hp["weight_decay"])
        lossf = torch.nn.HuberLoss(delta=1.0) if self.hp["loss"] == "huber" else torch.nn.MSELoss()
        Xtr, ytr = self._windows(Z, tr), torch.tensor(ys[tr], dtype=torch.float32)
        Xva, yva = self._windows(Z, va), torch.tensor(ys[va], dtype=torch.float32)
        best, best_state, bad = np.inf, None, 0
        bs = int(self.hp["batch_size"])
        for _epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(tr), generator=g)
            for i in range(0, len(tr), bs):
                b = perm[i:i + bs]
                opt.zero_grad()
                loss = lossf(net(Xtr[b]), ytr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(lossf(net(Xva), yva))
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net, self.best_val_loss, self.epochs = net, best, _epoch + 1

    # ------------------------------------------------------------------ predicting
    def predict(self, X: pd.DataFrame, rows: pd.Series | np.ndarray | None = None,
                mc_samples: int = 0) -> np.ndarray:
        """Predicted forward log return for `rows` (boolean mask) of X.
        For DL models, the window for row t uses rows t-W+1..t only (past data)."""
        X = X[self.features]
        rows = np.ones(len(X), bool) if rows is None else np.asarray(rows, bool)
        Z = self.xs.transform(X.to_numpy(np.float64))
        r = np.where(rows)[0]
        if self.kind == "naive":
            return np.zeros(len(r))
        if not self.is_deep:
            return self.model.predict(Z[r]) * self.ysd
        with torch.no_grad():
            xb = self._windows(Z, r)
            if mc_samples:
                self.net.train()  # MC dropout
                p = torch.stack([self.net(xb) for _ in range(mc_samples)]).mean(0)
                self.net.eval()
            else:
                p = self.net(xb)
        return p.numpy().astype(np.float64) * self.ysd

    # ------------------------------------------------------------------ persistence
    def to_bytes(self) -> bytes:
        state = {k: v for k, v in self.__dict__.items() if k not in ("net", "model")}
        if self.is_deep:
            buf = io.BytesIO()
            torch.save(self.net.state_dict(), buf)
            state["net_state"] = buf.getvalue()
        elif self.kind != "naive":
            state["model"] = self.model
        return pickle.dumps(state)

    @classmethod
    def from_bytes(cls, b: bytes) -> "Forecaster":
        state = pickle.loads(b)
        f = cls.__new__(cls)
        f.__dict__.update({k: v for k, v in state.items() if k != "net_state"})
        if f.is_deep:
            f.net = make_net(f.kind, len(f.features), f.hp)
            f.net.load_state_dict(torch.load(io.BytesIO(state["net_state"]), weights_only=True))
            f.net.eval()
        return f


class Ensemble:
    """Seed ensemble: mean = forecast, std across seeds = uncertainty."""

    def __init__(self, members: list[Forecaster]):
        self.members = members
        self.kind, self.horizon, self.hp = members[0].kind, members[0].horizon, members[0].hp
        self.train_end = members[0].train_end

    def predict(self, X, rows=None) -> tuple[np.ndarray, np.ndarray]:
        P = np.stack([m.predict(X, rows) for m in self.members])
        return P.mean(0), P.std(0)

    def save(self, fp) -> None:
        with open(fp, "wb") as f:
            pickle.dump([m.to_bytes() for m in self.members], f)

    @classmethod
    def load(cls, fp) -> "Ensemble":
        with open(fp, "rb") as f:
            return cls([Forecaster.from_bytes(b) for b in pickle.load(f)])
