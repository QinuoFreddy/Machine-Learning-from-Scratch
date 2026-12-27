import unittest
import numpy as np

from models import KNN, LinearRegression, LogisticRegression


class ModelsTest(unittest.TestCase):
    def test_knn_votes_and_tie(self):
        X = [[0.], [1.], [2.]]
        model = KNN(3).fit(X, ["a", "b", "b"])
        self.assertEqual(model.predict([[0.]])[0], "b")
        self.assertEqual(KNN(2).fit(X, [4, 2, 1]).predict([[0.]])[0], 2)

    def test_errors(self):
        with self.assertRaises(ValueError):
            KNN(4).fit([[0.]], [0])
        with self.assertRaises(ValueError):
            LinearRegression().fit([[1.], [2.]], [1])
        with self.assertRaises(ValueError):
            LogisticRegression().fit([[0.], [2.]], [0, 2])
        with self.assertRaises(ValueError):
            KNN(1).fit([[0.]], [1]).predict([[1., 2.]])

    def test_line(self):
        x = np.arange(-3, 4, dtype=float).reshape(-1, 1)
        model = LinearRegression(steps=300).fit(x, 2 * x[:, 0] - 1)
        np.testing.assert_allclose(model.predict([[4.], [5.]]), [7., 9.])
        self.assertLess(model.losses[-1], model.losses[0])

    def test_sigmoid_extremes(self):
        with np.errstate(over="raise"):
            p = LogisticRegression.sigmoid(np.array([-1000., 0., 1000.]))
        np.testing.assert_allclose(p, [0, 0.5, 1])

    def test_logistic_probabilities(self):
        X = [[-2.], [-1.], [1.], [2.]]
        model = LogisticRegression().fit(X, [0, 0, 1, 1])
        np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(X), [0, 0, 1, 1])
        self.assertLess(model.losses[-1], model.losses[0])

    def test_gradients_by_finite_differences(self):
        X = np.array([[1., 3.], [2., 1.], [-1., 0.]])
        y = np.array([1., 0., 1.])
        t = np.array([0.4, 0.1, -0.2])
        eps = 1e-6
        for model in (LinearRegression(), LogisticRegression()):
            def loss(v):
                return model._loss_and_residual(X @ v[:-1] + v[-1], y)[0]
            _, residual = model._loss_and_residual(X @ t[:-1] + t[-1], y)
            analytic = np.r_[X.T @ residual / len(X), residual.mean()]
            numeric = [(loss(t + d) - loss(t - d)) / (2 * eps)
                       for d in np.eye(3) * eps]
            np.testing.assert_allclose(analytic, numeric, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
