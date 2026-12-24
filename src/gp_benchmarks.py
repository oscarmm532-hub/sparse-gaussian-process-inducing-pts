import numpy as np
from sparse_gp import exact_gp_predict, select_inducing_points, sparse_gp_predict


def generate_nonlinear_data(
    n_train: int = 450,
    n_test: int = 220,
    noise_std: float = 0.22,
    seed: int = 42,
) -> dict:
  """Genera una señal no lineal multi-frecuencia con un hueco central opcional."""
  rng = np.random.default_rng(seed)
  X_train = np.sort(rng.uniform(-5.0, 5.0, size=n_train)).reshape(-1, 1)
  X_test = np.linspace(-5.4, 5.4, n_test).reshape(-1, 1)

  def _true_fn(x: np.ndarray) -> np.ndarray:
    return np.sin(1.25 * x) + 0.55 * np.cos(0.6 * x) - 0.12 * x + 0.25 * np.sin(2.4 * x)

  y_true_train = _true_fn(X_train.ravel())
  y_true_test = _true_fn(X_test.ravel())
  y_train = y_true_train + rng.normal(0.0, noise_std, size=n_train)

  return {
      "X_train": X_train,
      "y_train": y_train,
      "X_test": X_test,
      "y_true_test": y_true_test,
      "noise_var": float(noise_std**2),
  }


def compute_metrics(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> tuple[float, float]:
  """Calcula RMSE y Negative Log Predictive Density (NLPD)."""
  rmse = float(np.sqrt(np.mean((y_true - mean) ** 2)))
  var = np.maximum(std**2, 1e-9)
  nlpd = float(0.5 * np.mean(np.log(2.0 * np.pi * var) + ((y_true - mean) ** 2) / var))
  return rmse, nlpd


def run_m_sweep(
    data: dict,
    m_values: list[int],
    method: str = "FITC",
    strategy: str = "quantile",
    length_scale: float = 0.75,
    variance: float = 1.0,
    seed: int = 42,
) -> tuple[dict, list[dict]]:
  """Ejecuta Exact GP y un barrido de Sparse GP variando el número de puntos inductores M."""
  exact = exact_gp_predict(
      data["X_train"],
      data["y_train"],
      data["X_test"],
      length_scale=length_scale,
      variance=variance,
      noise_var=data["noise_var"],
  )
  ex_rmse, ex_nlpd = compute_metrics(data["y_true_test"], exact["mean"], exact["std"])
  exact["rmse"] = ex_rmse
  exact["nlpd"] = ex_nlpd

  rows = []
  for m in m_values:
    Z = select_inducing_points(data["X_train"], m=m, strategy=strategy, seed=seed)
    sp = sparse_gp_predict(
        data["X_train"],
        data["y_train"],
        data["X_test"],
        Z=Z,
        method=method,
        length_scale=length_scale,
        variance=variance,
        noise_var=data["noise_var"],
    )
    sp_rmse, sp_nlpd = compute_metrics(data["y_true_test"], sp["mean"], sp["std"])
    rows.append({
        "M (Inducing Pts)": int(m),
        "Method": method,
        "Runtime (ms)": round(sp["runtime_ms"], 2),
        "Speedup vs Exact": round(exact["runtime_ms"] / max(sp["runtime_ms"], 1e-4), 2),
        "RMSE": round(sp_rmse, 4),
        "NLPD": round(sp_nlpd, 4),
    })

  return exact, rows
