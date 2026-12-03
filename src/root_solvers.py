
"""
PRJ-13: Computational Epidemiology
Numerical methods for nonlinear equations.
"""

import numpy as np


class RootSolver:
    """Numerical methods for finding roots of equations."""

    @staticmethod
    def bisection(f, a, b, tol=1e-12, max_iter=10000):
        """Find a root using the bisection method."""

        fa = f(a)
        fb = f(b)

        history = []

        if fa == 0:
            return a, 0, [a], True

        if fb == 0:
            return b, 0, [b], True

        if fa * fb > 0:
            raise ValueError(
                "The interval must bracket a root."
            )

        for iteration in range(1, max_iter + 1):

            c = a + (b - a) / 2
            fc = f(c)

            history.append(c)

            if fc == 0 or (b - a) / 2 < tol:
                return c, iteration, history, True

            if fa * fc < 0:
                b = c
                fb = fc
            else:
                a = c
                fa = fc

        return c, max_iter, history, False

    @staticmethod
    def fixed_point(g, x0, tol=1e-12, max_iter=10000):
        """Find a root using fixed-point iteration."""

        x = float(x0)
        history = []

        for iteration in range(1, max_iter + 1):

            x_new = g(x)

            history.append(x_new)

            if not np.isfinite(x_new):
                return x_new, iteration, history, False

            if abs(x_new - x) < tol:
                return x_new, iteration, history, True

            x = x_new

        return x, max_iter, history, False

    @staticmethod
    def secant(f, x0, x1, tol=1e-12, max_iter=10000):
        """Find a root using the secant method."""

        x0 = float(x0)
        x1 = float(x1)

        f0 = f(x0)
        f1 = f(x1)

        history = []

        if f0 == 0:
            return x0, 0, [x0], True

        if f1 == 0:
            return x1, 0, [x1], True

        for iteration in range(1, max_iter + 1):

            denominator = f1 - f0

            if denominator == 0:
                return x1, iteration - 1, history, False

            x2 = x1 - f1 * (x1 - x0) / denominator

            history.append(x2)

            if not np.isfinite(x2):
                return x2, iteration, history, False

            f2 = f(x2)

            if not np.isfinite(f2):
                return x2, iteration, history, False

            if f2 == 0 or (
                abs(x2 - x1) < tol and abs(f2) < tol
            ):
                return x2, iteration, history, True

            x0 = x1
            f0 = f1

            x1 = x2
            f1 = f2

        return x1, max_iter, history, False

    @staticmethod
    def newton(f, df, x0, tol=1e-12, max_iter=10000):
        """Find a root using the Newton-Raphson method."""

        x = float(x0)
        history = []

        for iteration in range(1, max_iter + 1):

            fx = f(x)
            dfx = df(x)

            if not np.isfinite(fx) or not np.isfinite(dfx):
                return x, iteration - 1, history, False

            if fx == 0:
                return x, iteration - 1, history, True

            if dfx == 0:
                return x, iteration - 1, history, False

            x_new = x - fx / dfx

            history.append(x_new)

            if not np.isfinite(x_new):
                return x_new, iteration, history, False

            f_new = f(x_new)

            if not np.isfinite(f_new):
                return x_new, iteration, history, False

            if f_new == 0 or (
                abs(x_new - x) < tol and abs(f_new) < tol
            ):
                return x_new, iteration, history, True

            x = x_new

        return x, max_iter, history, False
