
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
