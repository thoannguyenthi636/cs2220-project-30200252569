
"""
PRJ-13: Computational Epidemiology
Numerical differentiation, Taylor approximation
and floating-point error analysis.
"""

import numpy as np


class ErrorAnalyzer:

    @staticmethod
    def forward(f, x, h):
        return (f(x + h) - f(x)) / h

    @staticmethod
    def backward(f, x, h):
        return (f(x) - f(x - h)) / h

    @staticmethod
    def central(f, x, h):
        return (f(x + h) - f(x - h)) / (2 * h)

    @staticmethod
    def second_derivative(f, x, h):
        return (
            f(x + h) - 2 * f(x) + f(x - h)
        ) / h**2

    @staticmethod
    def growth_rate(f, x, h, method="central"):

        methods = {
            "forward": ErrorAnalyzer.forward,
            "backward": ErrorAnalyzer.backward,
            "central": ErrorAnalyzer.central
        }

        derivative = methods[method](f, x, h)

        return derivative / f(x)

    @staticmethod
    def effective_reproduction(
        f, x, h, gamma=0.1, method="central"
    ):

        growth = ErrorAnalyzer.growth_rate(
            f, x, h, method
        )

        return 1 + growth / gamma

    @staticmethod
    def exact_derivatives(t):
        """Analytical derivatives of the outbreak model."""

        t = np.asarray(t, dtype=float)

        A = 2000.0
        k = 0.09
        peak_day = 45.0

        z = np.exp(-k * (t - peak_day))

        I = 27 * A * z / (2 + z)**3

        d1 = (
            54 * A * k * z * (z - 1)
            / (2 + z)**4
        )

        d2 = (
            54 * A * k**2 * z
            * (2*z**2 - 7*z + 2)
            / (2 + z)**5
        )

        d3 = (
            108 * A * k**3 * z
            * (2*z**3 - 17*z**2 + 20*z - 2)
            / (2 + z)**6
        )

        return I, d1, d2, d3

    @staticmethod
    def taylor(t, t0, derivatives, order):
        """Evaluate Taylor polynomial of order 1, 2 or 3."""

        dt = np.asarray(t, dtype=float) - t0

        f0, d1, d2, d3 = derivatives

        if order not in [1, 2, 3]:
            raise ValueError("Order must be 1, 2 or 3.")

        result = f0 + d1 * dt

        if order >= 2:
            result += d2 * dt**2 / 2

        if order >= 3:
            result += d3 * dt**3 / 6

        return result

    @staticmethod
    def h_sweep(f, x, exact_derivative, h_values):

        methods = {
            "Forward": ErrorAnalyzer.forward,
            "Backward": ErrorAnalyzer.backward,
            "Central": ErrorAnalyzer.central
        }

        results = []

        for h in h_values:

            for method, solver in methods.items():

                approximation = solver(f, x, h)

                results.append({
                    "Method": method,
                    "h": h,
                    "Approximation": approximation,
                    "Exact_Derivative": exact_derivative,
                    "Absolute_Error": abs(
                        approximation - exact_derivative
                    )
                })

        return results
