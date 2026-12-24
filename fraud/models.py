"""Three detectors and one calibrator. Each detector returns log-odds; higher is more suspicious."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import INDEX

FEWEST_FRAUDS = 5  # with fewer known frauds, keep the uncalibrated score


class Rules:
    """What a fraud team might have written before the gift card fraud began. It never learns."""

    def fit(self, X, y, weight=None) -> Rules:
        return self

    def score(self, X) -> np.ndarray:
        def value(name):
            return X[:, INDEX[name]]
        points = (3 * (value("device_cards_week") >= 1)
                  + 2 * value("new_device")
                  + 1 * (value("new_device") * (value("amount_vs_card") > 1.5))
                  + 1 * (value("card_last_hour") >= 2)
                  + 1 * (value("card_last_day") >= 4)
                  + 2 * value("newly_abroad")
                  + 1 * (value("abroad") * value("card_last_day") >= 1)
                  + 1 * (value("amount_vs_card") > 2)
                  + 1 * value("night"))
        return points - 6.0  # no points means about 0.25%


class Logistic:
    def fit(self, X, y, weight=None) -> Logistic:
        self.scale = StandardScaler().fit(X)
        self.model = LogisticRegression(alpha=1.0, max_iter=500).fit(self.scale.transform(X), y, sample_weight=weight)
        return self

    def score(self, X) -> np.ndarray:
        return self.model.decision_function(self.scale.transform(X))


class Boosting:
    def fit(self, X, y, weight=None) -> Boosting:
        self.model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, max_leaf_nodes=12,
                                                    min_samples_leaf=30, l2_regularization=5.0, early_stopping=False)
        self.model.fit(X, y, sample_weight=weight)
        return self

    def score(self, X) -> np.ndarray:
        return self.model.decision_function(X)


MODELS = {"rules": Rules, "logistic": Logistic, "boosting": Boosting}


class Platt:
    """Turn log-odds into probabilities with two numbers, fitted on payments the detector was not trained on."""

    def __init__(self, slope: float = 1.0, shift: float = 0.0):
        self.slope, self.shift = slope, shift

    @classmethod
    def fit(cls, score, y, weight=None) -> Platt:
        if y.sum() < FEWEST_FRAUDS or y.all():
            return cls()
        line = LogisticRegression(alpha=0.1).fit(score[:, None], y, sample_weight=weight)
        slope = float(line.coef_[0, 0])
        return cls(slope, float(line.intercept_[0])) if slope > 0 else cls()

    def chance(self, score) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self.slope * score + self.shift, -30, 30)))
