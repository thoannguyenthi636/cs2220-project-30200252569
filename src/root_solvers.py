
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
