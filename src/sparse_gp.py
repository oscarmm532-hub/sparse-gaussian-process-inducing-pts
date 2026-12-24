import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def rbf_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    length_scale: float = 0.8,
    variance: float = 1.0,
) -> np.ndarray:
  """Kernel RBF (Squared Exponential) vectorizado para entradas 1D/2D."""
  X1 = np.atleast_2d(X1)
  X2 = np.atleast_2d(X2)
  if X1.ndim == 2 and X1.shape[0] == 1 and X1.shape[1] > 1:
    X1 = X1.T
  if X2.ndim == 2 and X2.shape[0] == 1 and X2.shape[1] > 1:
    X2 = X2.T
  sq_dist = (
      np.sum(X1**2, axis=1, keepdims=True)
      + np.sum(X2**2, axis=1)
      - 2.0 * (X1 @ X2.T)
  )
  return variance * np.exp(-0.5 * np.maximum(sq_dist, 0.0) / (length_scale**2))


def select_inducing_points(
    X: np.ndarray,
    m: int,
    strategy: str = "quantile",
    seed: int = 42,
) -> np.ndarray:
  """Selecciona M puntos inductores Z a partir de X."""
  x_flat = X.ravel()
  m = min(max(m, 2), len(x_flat))
  if strategy == "quantile":
    qs = np.linspace(0.02, 0.98, m)
    return np.quantile(x_flat, qs).reshape(-1, 1)
  if strategy == "uniform":
    return np.linspace(np.min(x_flat), np.max(x_flat), m).reshape(-1, 1)
  rng = np.random.default_rng(seed)
  idx = rng.choice(len(x_flat), size=m, replace=False)
  return np.sort(x_flat[idx]).reshape(-1, 1)


def exact_gp_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    length_scale: float = 0.8,
    variance: float = 1.0,
    noise_var: float = 0.04,
) -> dict:
  """GP Exacto O(N^3) mediante factorización de Cholesky."""
  t0 = time.perf_counter()
  n = len(X_train)
  K_nn = rbf_kernel(X_train, X_train, length_scale, variance)
  K_nn[np.diag_indices(n)] += noise_var + 1e-6

  c, lower = cho_factor(K_nn, lower=True)
  alpha = cho_solve((c, lower), y_train)

  K_sn = rbf_kernel(X_test, X_train, length_scale, variance)
  mean = K_sn @ alpha

  v = cho_solve((c, lower), K_sn.T)
  var_diag = np.maximum(
      variance + noise_var - np.sum(K_sn * v.T, axis=1), 1e-9
  )
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  return {
      "mean": mean.ravel(),
      "std": np.sqrt(var_diag),
      "runtime_ms": float(elapsed_ms),
  }


def sparse_gp_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    Z: np.ndarray,
    method: str = "FITC",
    length_scale: float = 0.8,
    variance: float = 1.0,
    noise_var: float = 0.04,
) -> dict:
  """Sparse GP O(NM^2) usando aproximación DTC o FITC."""
  t0 = time.perf_counter()
  m = len(Z)
  n = len(X_train)

  K_mm = rbf_kernel(Z, Z, length_scale, variance)
  K_mm[np.diag_indices(m)] += 1e-6
  c_mm, low_mm = cho_factor(K_mm, lower=True)

  K_mn = rbf_kernel(Z, X_train, length_scale, variance)
  K_ms = rbf_kernel(Z, X_test, length_scale, variance)

  # Matriz Lambda diagonal: 0 en DTC, diag(K_nn - Q_nn) en FITC
  if method.upper() == "FITC":
    V_mn = cho_solve((c_mm, low_mm), K_mn)
    q_diag = np.sum(K_mn * V_mn, axis=0)
    lam_diag = np.maximum(variance - q_diag, 0.0) + noise_var
  else:
    lam_diag = np.full(n, noise_var, dtype=float)

  inv_lam = 1.0 / lam_diag
  Sigma = K_mm + (K_mn * inv_lam[None, :]) @ K_mn.T
  Sigma[np.diag_indices(m)] += 1e-6
  c_sig, low_sig = cho_factor(Sigma, lower=True)

  rhs = K_mn @ (inv_lam * y_train.ravel())
  beta = cho_solve((c_sig, low_sig), rhs)
  mean = K_ms.T @ beta

  # Varianza predictiva posterior
  W1 = cho_solve((c_mm, low_mm), K_ms)
  W2 = cho_solve((c_sig, low_sig), K_ms)
  f_var = (
      variance
      - np.sum(K_ms * W1, axis=0)
      + np.sum(K_ms * W2, axis=0)
  )
  var_diag = np.maximum(f_var + noise_var, 1e-9)
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  return {
      "mean": mean.ravel(),
      "std": np.sqrt(var_diag),
      "runtime_ms": float(elapsed_ms),
      "Z": Z.ravel(),
  }
