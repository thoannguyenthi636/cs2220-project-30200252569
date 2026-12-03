# PRJ-13 — Computational Epidemiology & Public Health Analytics

## Epidemiological Compartment Modeling, Reproduction Thresholds & Outbreak Curve Reconstruction

### Project Information

- **Student:** Nguyễn Thị Thoan
- **Student ID:** 30200252569
- **Course:** CS 2220 — Numerical Methods in Computing
- **University:** Troy University
- **Project Code:** PRJ-13

## 1. Project Overview

This project develops a computational epidemiology modeling suite using numerical methods to investigate epidemic final size, vaccination thresholds, age-structured infection burden, spatial transmission, outbreak curve reconstruction, and numerical approximation errors.

## 2. Model Parameters

| Parameter | Assigned values |
|---|---|
| Age groups | 8 |
| Spatial regions | 20 |
| Basic reproduction number R0 | 1.15, 1.5, 2.0, 3.0, 4.5, 6.0 |
| Initial susceptible fraction S0 | 1.00, 0.85, 0.70, 0.55 |
| Recovery rate | 0.10 per day |
| Simulation period | 0–120 days |
| Interpolation degrees | 5, 9, 13 |
| Finite-difference step sizes | 1e-11 to 1e0 days |

## 3. Numerical Methods

### Workstream A — Linear Systems

- Gaussian elimination with partial pivoting
- LU factorization
- Jacobi iteration
- Gauss-Seidel iteration
- Successive Over-Relaxation (SOR)
- Spectral radius and condition number analysis

### Workstream B — Nonlinear Root Finding

- Bisection
- Fixed-Point iteration
- Secant method
- Newton-Raphson method
- Final epidemic size and critical vaccination coverage

### Workstream C — Polynomial Interpolation

- Lagrange interpolation
- Newton divided differences
- Uniform weekly and Chebyshev sampling
- Peak-timing error and negative interpolation artifacts

### Workstream D — Numerical Differentiation

- Forward, backward, and central finite differences
- Epidemic growth rate and effective reproduction proxy
- Epidemic peak and inflection points
- First-, second-, and third-order Taylor approximations
- Floating-point error and optimal step-size analysis

### Workstream E — Visualization

- Six required Matplotlib figures
- Interactive Bokeh vaccination policy dashboard

## 4. Installation and Execution

Clone the repository:

    git clone https://github.com/thoannguyenthi636/cs2220-project-30200252569.git

Navigate to the project directory:

    cd cs2220-project-30200252569

Install the required libraries:

    pip install -r requirements.txt

Launch Jupyter Notebook:

    jupyter notebook

Open `notebooks/main_analysis.ipynb` and run all cells in order.

Alternatively, open the notebook using Google Colab.

## 5. Repository Structure

    cs2220-project-30200252569/
    ├── README.md
    ├── requirements.txt
    ├── src/
    ├── notebooks/
    ├── data/
    ├── figures/
    └── report/

The `src/` directory contains custom numerical algorithms. The notebook integrates the algorithms and generates the numerical results, CSV tables, and visualizations.

## 6. Required Visualizations

### Figure 1 — Final Epidemic Size

![Figure 1](figures/fig1_final_epidemic_size.png)

### Figure 2 — Root-Finding Convergence

![Figure 2](figures/fig2_root_convergence.png)

### Figure 3 — Age-Structured and Spatial Analysis

![Figure 3](figures/fig3_age_spatial_convergence.png)

### Figure 4 — Epidemic Interpolation

![Figure 4](figures/fig4_epidemic_interpolation.png)

### Figure 5 — Epidemic Growth Rate and Effective Reproduction

![Figure 5](figures/fig5_growth_rate_reff.png)

### Figure 6 — Floating-Point Error and Taylor Approximation

![Figure 6](figures/fig6_floating_point_taylor.png)

## 7. Interactive Dashboard

[Download the SIR Vaccination Policy Explorer](figures/sir_vaccination_dashboard.html).

Download the HTML file and open it in a web browser. The dashboard allows users to adjust the basic reproduction number, vaccination coverage, and target attack rate.

## 8. Numerical Verification

The project includes verification procedures for:

- Linear solver accuracy and convergence
- Nonlinear root-finding residuals
- Epidemic threshold conditions
- Herd-immunity threshold limits
- Polynomial interpolation accuracy
- Numerical derivative accuracy
- Effective reproduction at the epidemic peak
- Taylor approximation and floating-point errors

The assigned final-size equation is retained for the original numerical experiment. A separate new-infection final-size equation is used for vaccination policy analysis and epidemic threshold verification.

## 9. Results and Report

Detailed numerical results are available in the `data/` directory. Figures and the interactive dashboard are available in `figures/`.

The final academic report will be included in the `report/` directory.
