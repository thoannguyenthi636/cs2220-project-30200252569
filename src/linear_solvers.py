
"""
PRJ-13: Computational Epidemiology
Direct and iterative linear system solvers.
"""

import numpy as np


class LinearSolver:
    """Numerical methods for solving A*x = b."""

    @staticmethod
    def gaussian_elimination(A, b):
        """Gaussian elimination with partial pivoting."""

        A = np.array(A, dtype=float, copy=True)
        b = np.array(b, dtype=float, copy=True)

        n = len(b)

        # Forward elimination
        for k in range(n):

            # Partial pivoting
            pivot = k + np.argmax(np.abs(A[k:, k]))

            if abs(A[pivot, k]) < 1e-14:
                raise ValueError("Singular matrix.")

            # Swap rows
            if pivot != k:
                A[[k, pivot]] = A[[pivot, k]]
                b[[k, pivot]] = b[[pivot, k]]

            # Eliminate entries below the pivot
            for i in range(k + 1, n):
                factor = A[i, k] / A[k, k]

                A[i, k:] -= factor * A[k, k:]
                b[i] -= factor * b[k]

        # Back substitution
        x = np.zeros(n)

        for i in range(n - 1, -1, -1):
            x[i] = (
                b[i] - np.dot(A[i, i+1:], x[i+1:])
            ) / A[i, i]

        return x
