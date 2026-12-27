"""Small, readable NumPy models. Samples are rows, features are columns."""
import numpy as np


def _features(X):
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("X must be a nonempty finite 2D array")
    return x


def _pair(X, y):
    x, y = _features(X), np.asarray(y)
    if y.shape != (len(x),):
        raise ValueError("y must have one value per row of X")
    return x, y


def _query(X, size):
    x = _features(X)
    if x.shape[1] != size:
        raise ValueError("Feature count does not match training data")
    return x


class KNN:
    """Uniform votes. Distance ties use training order, vote ties use sorted labels."""
    def __init__(self, k=3):
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = k

    def fit(self, X, y):
        x, y = _pair(X, y)
        if self.k > len(x):
            raise ValueError("k exceeds training size")
        self.x = x.copy()
        self.classes, self.ids = np.unique(y, return_inverse=True)
        return self

    def predict(self, X):
        predictions = []
        for row in _query(X, self.x.shape[1]):
            distance = np.sum((self.x - row) ** 2, axis=1)
            top = np.argsort(distance, kind="stable")[:self.k]
            votes = np.bincount(self.ids[top], minlength=len(self.classes))
            predictions.append(self.classes[votes.argmax()])
        return np.array(predictions)


class _GradientModel:
    def __init__(self, lr=0.1, steps=1000):
        if not np.isfinite(lr) or lr <= 0 or not isinstance(steps, int) or steps < 1:
            raise ValueError("Use a positive learning rate and positive integer steps")
        self.lr, self.steps = lr, steps

    def fit(self, X, y):
        x, y = _pair(X, y)
        target = y.astype(float)
        if not np.isfinite(target).all():
            raise ValueError("Targets must be finite")
        self._check_target(target)
        self.weights = np.zeros(x.shape[1])
        self.bias = 0.0
        self.losses = []
        for _ in range(self.steps):
            z = x @ self.weights + self.bias
            loss, residual = self._loss_and_residual(z, target)
            if not np.isfinite(loss):
                raise ValueError("Loss diverged. Scale features or lower the learning rate.")
            self.losses.append(float(loss))
            self.weights -= self.lr * (x.T @ residual) / len(x)
            self.bias -= self.lr * residual.mean()
        return self

    def _check_target(self, y):
        pass

    def _score(self, X):
        return _query(X, len(self.weights)) @ self.weights + self.bias


class LinearRegression(_GradientModel):
    def _loss_and_residual(self, z, y):
        residual = z - y
        return np.mean(residual ** 2) / 2, residual

    def predict(self, X):
        return self._score(X)


class LogisticRegression(_GradientModel):
    """Binary logistic regression with labels 0 and 1 and no regularization."""
    def _check_target(self, y):
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Binary targets must include both 0 and 1")

    @staticmethod
    def sigmoid(z):
        return np.exp(-np.logaddexp(0, -z))

    def _loss_and_residual(self, z, y):
        loss = np.mean(np.logaddexp(0, z) - y * z)
        return loss, self.sigmoid(z) - y

    def predict_proba(self, X):
        p = self.sigmoid(self._score(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
