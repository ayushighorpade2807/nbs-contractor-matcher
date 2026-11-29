"""A small PyTorch neural network with a scikit-learn interface.

Because it has ``fit`` / ``predict_proba`` / ``get_params``, it goes through exactly the same
grouped cross-validation, threshold tuning and evaluation as the scikit-learn models.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

from .config import SEED


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Feed-forward network for binary classification (accept / reject).

    Inputs are standardised inside the model, so it can be given raw features.
    Trained with Adam on binary cross-entropy; weight decay and dropout limit overfitting.
    """

    def __init__(self, hidden_sizes=(64, 32), dropout=0.1, lr=1e-3, weight_decay=1e-4,
                 epochs=30, batch_size=128, random_state=SEED):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def _network(self, n_in: int) -> nn.Module:
        layers, size = [], n_in
        for h in self.hidden_sizes:
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(self.dropout)]
            size = h
        layers.append(nn.Linear(size, 1))     # one logit: log-odds of accepting
        return nn.Sequential(*layers)

    def _tensor(self, X) -> torch.Tensor:
        X = np.asarray(X, dtype=np.float32)
        return torch.from_numpy((X - self.mean_) / self.scale_)

    def fit(self, X, y, eval_set=None):
        """Train the network. ``eval_set=(X_val, y_val)`` records a validation loss curve."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        torch.manual_seed(self.random_state)
        gen = torch.Generator().manual_seed(self.random_state)

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-6
        self.net_ = self._network(X.shape[1])

        Xt, yt = self._tensor(X), torch.from_numpy(y).unsqueeze(1)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        self.loss_history_, self.val_loss_history_ = [], []
        for _ in range(self.epochs):
            self.net_.train()
            total = 0.0
            for batch in torch.randperm(len(Xt), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(self.net_(Xt[batch]), yt[batch])
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            self.loss_history_.append(total / len(Xt))
            if eval_set is not None:
                self.val_loss_history_.append(self._loss(*eval_set, loss_fn))
        self.net_.eval()
        return self

    @torch.no_grad()
    def _loss(self, X, y, loss_fn) -> float:
        self.net_.eval()
        yt = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(1)
        return float(loss_fn(self.net_(self._tensor(X)), yt))

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        self.net_.eval()
        p = torch.sigmoid(self.net_(self._tensor(X))).squeeze(1).numpy().astype(float)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
