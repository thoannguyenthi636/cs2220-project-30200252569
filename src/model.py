
"""
PRJ-13: Computational Epidemiology
Domain model and assigned numerical parameters.
"""

import numpy as np


# Age and spatial structure
N_AGE_GROUPS = 8
N_REGIONS = 20

AGE_GROUPS = [
    "0-9", "10-19", "20-29", "30-39",
    "40-49", "50-59", "60-69", "70+"
]

# Epidemiological parameters
R0_VALUES = np.array([1.15, 1.5, 2.0, 3.0, 4.5, 6.0])
S0_VALUES = np.array([1.00, 0.85, 0.70, 0.55])

GAMMA = 0.10

# Outbreak timeline
T_START = 0
T_END = 120

# Interpolation parameters
INTERPOLATION_DEGREES = [5, 9, 13]

# Numerical differentiation parameters
H_MIN = 1e-11
H_MAX = 1e0

# Vaccination policy target
TARGET_ATTACK_RATE = 0.05


class EpidemicModel:
    """Mathematical model for epidemiological analysis."""

    def __init__(self, r0, s0, gamma=GAMMA):
        if not np.isfinite(r0) or r0 <= 0:
            raise ValueError("R0 must be finite and positive.")

        if not 0 <= s0 <= 1:
            raise ValueError("S0 must be between 0 and 1.")

        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("Gamma must be finite and positive.")

        self.r0 = float(r0)
        self.s0 = float(s0)
        self.gamma = float(gamma)
        self.beta = self.r0 * self.gamma

    def effective_reproduction_number(self):
        """Return the initial effective reproduction number."""
        return self.r0 * self.s0

    def initial_growth_rate(self):
        """Return the initial epidemic growth rate."""
        return self.beta * self.s0 - self.gamma

    def final_size_equation(self, x):
        """Return the assigned final-size residual f(x)."""
        return x - 1 + self.s0 * np.exp(-self.r0 * x)

    def final_size_derivative(self, x):
        """Return the analytical derivative f'(x)."""
        return 1 - self.r0 * self.s0 * np.exp(-self.r0 * x)

    def fixed_point_function(self, x):
        """Return the fixed-point mapping g(x)."""
        return 1 - self.s0 * np.exp(-self.r0 * x)

    
    def age_contact_matrix(self):
        """Construct a synthetic symmetric age-contact matrix."""

        activity = np.array([
            1.20, 1.40, 1.10, 1.15,
            1.00, 0.90, 0.75, 0.65
        ])

        C = np.zeros((N_AGE_GROUPS, N_AGE_GROUPS))

        for i in range(N_AGE_GROUPS):
            for j in range(N_AGE_GROUPS):
                C[i, j] = (
                    activity[i]
                    * activity[j]
                    * np.exp(-abs(i - j) / 1.5)
                )

        return C

    def normalize_contact_matrix(self, C):
        """Normalize a symmetric matrix by its spectral radius."""

        eigenvalues = np.linalg.eigvalsh(C)
        spectral_radius = np.max(np.abs(eigenvalues))

        if spectral_radius <= 0:
            raise ValueError("Spectral radius must be positive.")

        return C / spectral_radius

    def age_linear_system(self, alpha):
        """Construct the age-structured system A*x = b."""

        C = self.age_contact_matrix()
        M = self.normalize_contact_matrix(C)

        A = np.eye(N_AGE_GROUPS) - alpha * M
        b = np.full(N_AGE_GROUPS, 0.01)

        return A, b

    
    def spatial_contact_matrix(self):
        """Construct a spatial contact matrix for 20 regions."""

        W = np.zeros((N_REGIONS, N_REGIONS))

        rows = 4
        cols = 5

        for i in range(N_REGIONS):
            for j in range(N_REGIONS):
                row_i, col_i = divmod(i, cols)
                row_j, col_j = divmod(j, cols)

                distance = (
                    abs(row_i - row_j)
                    + abs(col_i - col_j)
                )

                if i == j:
                    W[i, j] = 1.0
                elif distance == 1:
                    W[i, j] = 0.25

        return W

    def spatial_linear_system(self, alpha):
        """Construct the spatial system A*x = b."""

        W = self.spatial_contact_matrix()
        M = self.normalize_contact_matrix(W)

        A = np.eye(N_REGIONS) - alpha * M

        b = np.zeros(N_REGIONS)
        b[0] = 0.01

        return A, b

    
    def outbreak_curve(self, t):
        """Return a synthetic asymmetric epidemic wave."""

        peak_cases = 2000.0
        growth_rate = 0.09
        peak_day = 45.0

        t = np.asarray(t, dtype=float)

        z = np.exp(
            -growth_rate * (t - peak_day)
        )

        return peak_cases * 27 * z / (2 + z)**3

