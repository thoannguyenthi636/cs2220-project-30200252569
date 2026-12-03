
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

    
    @staticmethod
    def lu_factorization(A):
        """LU factorization with partial pivoting."""

        U = np.array(A, dtype=float, copy=True)

        n = U.shape[0]

        L = np.eye(n)
        P = np.eye(n)

        for k in range(n):

            pivot = k + np.argmax(np.abs(U[k:, k]))

            if abs(U[pivot, k]) < 1e-14:
                raise ValueError("Singular matrix.")

            if pivot != k:
                U[[k, pivot]] = U[[pivot, k]]
                P[[k, pivot]] = P[[pivot, k]]

                L[[k, pivot], :k] = L[[pivot, k], :k]

            for i in range(k + 1, n):

                L[i, k] = U[i, k] / U[k, k]

                U[i, k:] -= L[i, k] * U[k, k:]

        return P, L, U

    @staticmethod
    def lu_solve(A, b):
        """Solve A*x = b using LU factorization."""

        P, L, U = LinearSolver.lu_factorization(A)

        b = np.array(b, dtype=float)
        pb = P @ b

        n = len(b)

        # Forward substitution
        y = np.zeros(n)

        for i in range(n):
            y[i] = (
                pb[i] - np.dot(L[i, :i], y[:i])
            ) / L[i, i]

        # Back substitution
        x = np.zeros(n)

        for i in range(n - 1, -1, -1):
            x[i] = (
                y[i] - np.dot(U[i, i+1:], x[i+1:])
            ) / U[i, i]

        return x

