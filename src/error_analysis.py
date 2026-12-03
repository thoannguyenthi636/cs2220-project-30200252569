
"""
PRJ-13: Computational Epidemiology
Numerical differentiation and error analysis.
"""

import numpy as np


class ErrorAnalyzer:
    """Numerical differentiation and error analysis."""

    @staticmethod
    def forward(f, x, h):
        """Forward finite difference."""

        return (f(x + h) - f(x)) / h

    @staticmethod
    def backward(f, x, h):
        """Backward finite difference."""

        return (f(x) - f(x - h)) / h

    @staticmethod
    def central(f, x, h):
        """Central finite difference."""

        return (f(x + h) - f(x - h)) / (2 * h)

    @staticmethod
    def second_derivative(f, x, h):
        """Central second derivative."""

        return (
            f(x + h) - 2 * f(x) + f(x - h)
        ) / h**2

    @staticmethod
    def growth_rate(f, x, h, method="central"):
        """Calculate instantaneous epidemic growth rate."""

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
        """Calculate effective reproduction proxy."""

        growth = ErrorAnalyzer.growth_rate(
            f, x, h, method
        )

        return 1 + growth / gamma
