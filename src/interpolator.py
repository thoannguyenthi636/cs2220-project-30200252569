
"""
PRJ-13: Computational Epidemiology
Polynomial interpolation methods.
"""

import numpy as np


class Interpolator:
    """Polynomial interpolation and node selection."""

    @staticmethod
    def lagrange(x_nodes, y_nodes, x):
        """Evaluate the Lagrange interpolating polynomial."""

        x_nodes = np.asarray(x_nodes, dtype=float)
        y_nodes = np.asarray(y_nodes, dtype=float)
        x = np.asarray(x, dtype=float)

        n = len(x_nodes)
        result = np.zeros_like(x)

        for i in range(n):

            term = np.ones_like(x) * y_nodes[i]

            for j in range(n):

                if i != j:
                    term *= (
                        (x - x_nodes[j])
                        / (x_nodes[i] - x_nodes[j])
                    )

            result += term

        return result

    @staticmethod
    def divided_difference(x_nodes, y_nodes):
        """Calculate Newton divided-difference coefficients."""

        x_nodes = np.asarray(x_nodes, dtype=float)
        coefficients = np.array(y_nodes, dtype=float)

        n = len(x_nodes)

        for j in range(1, n):

            for i in range(n - 1, j - 1, -1):

                coefficients[i] = (
                    coefficients[i] - coefficients[i - 1]
                ) / (
                    x_nodes[i] - x_nodes[i - j]
                )

        return coefficients

    @staticmethod
    def newton(x_nodes, y_nodes, x):
        """Evaluate the Newton interpolating polynomial."""

        x_nodes = np.asarray(x_nodes, dtype=float)
        x = np.asarray(x, dtype=float)

        coefficients = Interpolator.divided_difference(
            x_nodes, y_nodes
        )

        n = len(coefficients)

        result = np.ones_like(x) * coefficients[-1]

        for i in range(n - 2, -1, -1):

            result = (
                result * (x - x_nodes[i])
                + coefficients[i]
            )

        return result

    @staticmethod
    def uniform_nodes(a, b, degree):
        """Generate equally spaced interpolation nodes."""

        return np.linspace(a, b, degree + 1)

    @staticmethod
    def chebyshev_nodes(a, b, degree):
        """Generate Chebyshev interpolation nodes."""

        n = degree + 1
        k = np.arange(n)

        nodes = (
            (a + b) / 2
            + (b - a) / 2
            * np.cos((2 * k + 1) * np.pi / (2 * n))
        )

        return np.sort(nodes)
