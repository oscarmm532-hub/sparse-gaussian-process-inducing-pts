import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from gp_benchmarks import compute_metrics, generate_nonlinear_data, run_m_sweep
from sparse_gp import select_inducing_points, sparse_gp_predict

st.set_page_config(
    page_title="Sparse GP Inducing Points Lab",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Sparse Gaussian Process: Inducing Points (DTC & FITC)")
st.markdown(
    "From-scratch **Sparse Gaussian Process** built with **Python**, **NumPy**, **SciPy**,"
    " **Pandas**, **Matplotlib**, and **Streamlit**, comparing **DTC / FITC** $\\mathcal{O}(NM^2)$"
    " scaling against **Exact GP** $\\mathcal{O}(N^3)$ in runtime, **RMSE**, **NLPD**, and $\\pm 2\\sigma$ uncertainty."
)

with st.sidebar:
  st.header("Gaussian Process Controls")
  n_train = st.slider("Training Points (N)", 200, 900, 500, 50)
  m_inducing = st.slider("Inducing Points (M)", 6, 80, 24, 2)
  method = st.selectbox("Sparse Approximation", ["FITC", "DTC"], index=0)
  strategy = st.selectbox("Inducing Selection", ["quantile", "uniform", "random"], index=0)
  length_scale = st.slider("RBF Length Scale (ℓ)", 0.25, 1.80, 0.70, 0.05)
  noise_std = st.slider("Observation Noise (σₙ)", 0.08, 0.45, 0.22, 0.02)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

data = generate_nonlinear_data(n_train=n_train, noise_std=noise_std, seed=int(seed))
m_values = sorted(list({8, 16, 24, 40, 60, m_inducing}))
m_values = [m for m in m_values if m < n_train]

exact_res, sweep_rows = run_m_sweep(
    data,
    m_values=m_values,
    method=method,
    strategy=strategy,
    length_scale=length_scale,
    variance=1.0,
    seed=int(seed),
)

Z_sel = select_inducing_points(data["X_train"], m=m_inducing, strategy=strategy, seed=int(seed))
sparse_res = sparse_gp_predict(
    data["X_train"],
    data["y_train"],
    data["X_test"],
    Z=Z_sel,
    method=method,
    length_scale=length_scale,
    variance=1.0,
    noise_var=data["noise_var"],
)
sp_rmse, sp_nlpd = compute_metrics(data["y_true_test"], sparse_res["mean"], sparse_res["std"])
speedup = exact_res["runtime_ms"] / max(sparse_res["runtime_ms"], 1e-4)

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{method} Runtime (M={m_inducing})", f"{sparse_res['runtime_ms']:.2f} ms", delta=f"{speedup:.1f}x faster vs Exact")
m2.metric(f"Exact GP Runtime (N={n_train})", f"{exact_res['runtime_ms']:.2f} ms")
m3.metric(f"{method} RMSE", f"{sp_rmse:.4f}", delta=f"{sp_rmse - exact_res['rmse']:+.4f} vs Exact")
m4.metric(f"{method} NLPD", f"{sp_nlpd:.3f}", delta=f"Exact: {exact_res['nlpd']:.3f}")

col_fit, col_scale = st.columns([1.22, 1.0])

with col_fit:
  st.subheader(f"1. Predictive Mean & ±2σ Bands (Exact vs. {method})")
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.4), dpi=120)
  xt = data["X_test"].ravel()
  ax1.scatter(data["X_train"].ravel(), data["y_train"], s=10, alpha=0.25, color="#64748b", label="Training Data")
  ax1.plot(xt, data["y_true_test"], color="#111827", linestyle=":", linewidth=1.6, label="True Function")
  ax1.plot(xt, exact_res["mean"], color="#10b981", linewidth=2.0, linestyle="--", label="Exact GP Mean")
  ax1.plot(xt, sparse_res["mean"], color="#2563eb", linewidth=2.3, label=f"{method} Mean (M={m_inducing})")
  ax1.fill_between(
      xt,
      sparse_res["mean"] - 2.0 * sparse_res["std"],
      sparse_res["mean"] + 2.0 * sparse_res["std"],
      color="#2563eb",
      alpha=0.16,
      label=f"{method} ±2σ Band",
  )
  y_floor = float(np.min(data["y_train"])) - 0.35
  ax1.scatter(sparse_res["Z"], np.full_like(sparse_res["Z"], y_floor), marker="^", s=34, color="#dc2626", zorder=5, label="Inducing Points (Z)")
  ax1.set_xlabel("x")
  ax1.set_ylabel("y")
  ax1.set_title(f"Sparse GP ({method}, M={m_inducing}) vs. Exact GP (N={n_train})", fontsize=10.1, fontweight="bold")
  ax1.legend(fontsize=7.6, loc="upper right", ncol=2)
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.13)
  st.pyplot(fig1)
  plt.close(fig1)

with col_scale:
  st.subheader("2. Accuracy & Runtime Scaling vs. M")
  df_sweep = pd.DataFrame(sweep_rows)
  fig2, (ax_err, ax_t) = plt.subplots(2, 1, figsize=(5.8, 4.4), dpi=120, sharex=True)
  ax_err.plot(df_sweep["M (Inducing Pts)"], df_sweep["RMSE"], marker="o", linewidth=2.0, color="#2563eb", label=f"{method} RMSE")
  ax_err.axhline(exact_res["rmse"], color="#10b981", linestyle="--", linewidth=1.6, label="Exact GP RMSE")
  ax_err.set_ylabel("RMSE")
  ax_err.legend(fontsize=7.8)
  ax_err.grid(True, linestyle="--", alpha=0.35)

  ax_t.plot(df_sweep["M (Inducing Pts)"], df_sweep["Runtime (ms)"], marker="s", linewidth=2.0, color="#dc2626", label=f"{method} Time (ms)")
  ax_t.axhline(exact_res["runtime_ms"], color="#111827", linestyle="--", linewidth=1.6, label="Exact GP Time")
  ax_t.set_xlabel("Inducing Points (M)")
  ax_t.set_ylabel("Runtime (ms)")
  ax_t.legend(fontsize=7.8)
  ax_t.grid(True, linestyle="--", alpha=0.35)

  fig2.subplots_adjust(left=0.14, right=0.97, top=0.92, bottom=0.13, hspace=0.22)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Benchmark Summary Table")
st.dataframe(pd.DataFrame(sweep_rows), use_container_width=True, hide_index=True)
