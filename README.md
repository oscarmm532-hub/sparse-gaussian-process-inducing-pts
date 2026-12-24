# Sparse Gaussian Process: Inducing Points (DTC & FITC)

A from-scratch **Sparse Gaussian Process** benchmark built with **Python**, **NumPy**, **SciPy**, **Pandas**, **Matplotlib**, and **Streamlit**, comparing **DTC** and **FITC** inducing-point approximations ($\mathcal{O}(NM^2)$) against **Exact GP** ($\mathcal{O}(N^3)$) in wall-clock runtime speedup, **RMSE**, **NLPD**, and $\pm 2\sigma$ predictive uncertainty bands.

🚀 **Live Demo:** [Try the Sparse GP Inducing Points Lab Here](https://oscar-sparse-gp-inducing.streamlit.app/)

## Modular Sparse GP Architecture
```mermaid
flowchart LR
    A["Nonlinear Noisy Data<br/>N Training Samples"] --> B["Inducing Point Selection (M ≪ N)<br/>Quantile • Uniform • Random"]
    A --> C["Exact GP Baseline<br/>Cholesky O(N³)"]
    B --> D["Sparse GP Engine<br/>DTC / FITC • O(NM²)"]
    C & D --> E["Scaling Diagnostics<br/>Speedup • RMSE • NLPD • ±2σ Bands"]
```

## Project Structure
* `src/sparse_gp.py` — Implements the vectorized **RBF kernel**, inducing-point selection strategies (`quantile`, `uniform`, `random`), **Exact GP** via Cholesky factorization, and **Sparse GP (DTC & FITC)** approximations.
* `src/gp_benchmarks.py` — Generates multi-frequency nonlinear regression datasets and executes inducing-point sweeps across $M$, computing **RMSE**, **NLPD**, and runtime speedup vs. Exact GP.
* `app.py` — Interactive Streamlit workstation with controls for sample count ($N$), inducing points ($M$), approximation method (DTC vs. FITC), selection strategy, RBF length scale ($\ell$), and observation noise ($\sigma_n$), plotting predictive means with $\pm 2\sigma$ bands and scaling curves.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Cholesky-Based Numerical Stability:** Solves both Exact GP and Sparse GP linear systems using `scipy.linalg.cho_factor` / `cho_solve` with jitter regularization.
* **DTC vs. FITC Residual Variance Correction:** Contrasts Deterministic Training Conditional (zero diagonal correction) against Fully Independent Training Conditional ($\text{diag}(K_{NN} - Q_{NN})$) to evaluate uncertainty calibration.
* **Complexity Scaling Benchmarks:** Quantifies empirical speedup and accuracy trade-offs as $M$ scales relative to $N$.
<img width="919" height="391" alt="image" src="https://github.com/user-attachments/assets/f6b07658-7921-47a5-bd0b-94e4cbfdb973" />

