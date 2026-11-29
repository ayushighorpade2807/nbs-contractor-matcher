import numpy as np
import torch
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from contractor_matcher.config import FEATURE_COLS
from contractor_matcher.torch_model import TorchMLPClassifier


def test_learns_and_returns_probabilities(small_data):
    offers = small_data[1]
    X, y = offers[FEATURE_COLS], offers["accepted"].to_numpy()
    m = TorchMLPClassifier(epochs=10).fit(X[:2400], y[:2400])
    p = m.predict_proba(X[2400:])
    assert p.shape == (600, 2)
    assert np.allclose(p.sum(axis=1), 1)
    assert roc_auc_score(y[2400:], p[:, 1]) > 0.75
    assert m.loss_history_[-1] < m.loss_history_[0]


def test_reproducible_and_clonable(small_data):
    offers = small_data[1]
    X, y = offers[FEATURE_COLS].iloc[:500], offers["accepted"].iloc[:500]
    a = TorchMLPClassifier(epochs=3).fit(X, y).predict_proba(X)
    b = clone(TorchMLPClassifier(epochs=3)).fit(X, y).predict_proba(X)
    assert np.allclose(a, b)


def test_network_shape():
    m = TorchMLPClassifier(hidden_sizes=(16, 8)).fit(np.random.rand(50, 7), np.r_[np.zeros(25), np.ones(25)])
    linears = [layer for layer in m.net_ if isinstance(layer, torch.nn.Linear)]
    assert [(lin.in_features, lin.out_features) for lin in linears] == [(7, 16), (16, 8), (8, 1)]
