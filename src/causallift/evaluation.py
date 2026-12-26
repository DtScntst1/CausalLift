"""Uplift evaluation metrics (generalized Qini, Uplift@K, decile calibration)."""

import numpy as np
import pandas as pd
from sklearn.metrics import auc


def qini_curve_general(
    y_true: pd.Series | np.ndarray,
    uplift: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Radcliffe (2007) Qini curve for binary or continuous outcomes."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    u_arr = np.asarray(uplift, dtype=np.float64)
    t_arr = np.asarray(treatment, dtype=np.int64)

    desc_idx = np.argsort(u_arr, kind="mergesort")[::-1]
    y_sorted = y_arr[desc_idx]
    t_sorted = t_arr[desc_idx]
    u_sorted = u_arr[desc_idx]

    y_ctrl = np.where(t_sorted == 0, y_sorted, 0.0)
    y_trmnt = np.where(t_sorted == 1, y_sorted, 0.0)

    distinct_idx = np.where(np.diff(u_sorted))[0]
    threshold_idx = np.r_[distinct_idx, u_sorted.size - 1]

    num_trmnt = np.cumsum(t_sorted, dtype=np.float64)[threshold_idx]
    sum_trmnt = np.cumsum(y_trmnt, dtype=np.float64)[threshold_idx]
    num_all = threshold_idx + 1
    num_ctrl = num_all - num_trmnt
    sum_ctrl = np.cumsum(y_ctrl, dtype=np.float64)[threshold_idx]

    ratio = np.divide(num_trmnt, num_ctrl, out=np.zeros_like(num_trmnt), where=num_ctrl != 0)
    curve_values = sum_trmnt - sum_ctrl * ratio

    if num_all.size == 0 or curve_values[0] != 0 or num_all[0] != 0:
        num_all = np.r_[0, num_all]
        curve_values = np.r_[0.0, curve_values]

    return num_all, curve_values


def qini_auc_general(
    y_true: pd.Series | np.ndarray,
    uplift: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
) -> float:
    """Compute normalized Area Under the Qini Curve for binary or continuous outcomes."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    t_arr = np.asarray(treatment, dtype=np.int64)

    x_actual, y_actual = qini_curve_general(y_arr, uplift, t_arr)
    perfect_rank = y_arr * t_arr - y_arr * (1 - t_arr)
    x_perfect, y_perfect = qini_curve_general(y_arr, perfect_rank, t_arr)

    x_base = np.array([0.0, float(x_perfect[-1])])
    y_base = np.array([0.0, float(y_perfect[-1])])

    auc_base = auc(x_base, y_base)
    auc_perfect = auc(x_perfect, y_perfect) - auc_base
    if auc_perfect == 0.0:
        return 0.0
    auc_actual = auc(x_actual, y_actual) - auc_base
    return float(auc_actual / auc_perfect)


def uplift_at_k_general(
    y_true: pd.Series | np.ndarray,
    uplift: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    k: float = 0.2,
) -> float:
    """Compute empirical treated-vs-control uplift in the top k fraction by score."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    u_arr = np.asarray(uplift, dtype=np.float64)
    t_arr = np.asarray(treatment, dtype=np.int64)

    n_top = max(1, int(round(len(y_arr) * k)))
    top_idx = np.argsort(u_arr, kind="mergesort")[::-1][:n_top]
    y_top = y_arr[top_idx]
    t_top = t_arr[top_idx]

    t_vals = y_top[t_top == 1]
    c_vals = y_top[t_top == 0]
    if len(t_vals) == 0 or len(c_vals) == 0:
        return 0.0
    return float(t_vals.mean() - c_vals.mean())


def evaluate_uplift_scores(
    y_true: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    scores_by_model: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compare targeting strategies on held-out RCT data using generalized uplift metrics."""
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)

    rows = []
    for name, score in scores_by_model.items():
        score_arr = np.asarray(score, dtype=float)
        _, curve_y = qini_curve_general(y_arr, score_arr, t_arr)
        top20_gain = curve_y[max(1, int(len(curve_y) * 0.2))] if len(curve_y) > 1 else 0.0
        rows.append(
            {
                "model": name,
                "qini_auc": round(qini_auc_general(y_arr, score_arr, t_arr), 4),
                "uplift_at_20pct": round(uplift_at_k_general(y_arr, score_arr, t_arr, k=0.2), 4),
                "uplift_at_40pct": round(uplift_at_k_general(y_arr, score_arr, t_arr, k=0.4), 4),
                "inc_gain_total": round(float(curve_y[-1]), 2),
                "pred_tau_mean": round(float(np.mean(score_arr)), 4),
                "pred_tau_std": round(float(np.std(score_arr)), 4),
            }
        )

    return pd.DataFrame(rows).sort_values("qini_auc", ascending=False).reset_index(drop=True)


def compute_uplift_by_decile(
    y_true: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    score: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute empirical treated-vs-control uplift inside ranked predicted score bins."""
    frame = pd.DataFrame(
        {
            "y": np.asarray(y_true, dtype=float),
            "t": np.asarray(treatment, dtype=int),
            "score": np.asarray(score, dtype=float),
        }
    )
    ranks = frame["score"].rank(method="first", ascending=False)
    frame["decile"] = pd.qcut(ranks, q=n_bins, labels=range(1, n_bins + 1))

    rows = []
    for decile, grp in frame.groupby("decile", observed=True):
        treated = grp[grp["t"] == 1]
        control = grp[grp["t"] == 0]
        t_mean = float(treated["y"].mean()) if len(treated) else 0.0
        c_mean = float(control["y"].mean()) if len(control) else 0.0
        rows.append(
            {
                "decile": int(decile),
                "n_total": len(grp),
                "n_treated": len(treated),
                "n_control": len(control),
                "mean_pred_score": round(float(grp["score"].mean()), 4),
                "treated_mean_y": round(t_mean, 4),
                "control_mean_y": round(c_mean, 4),
                "empirical_uplift": round(t_mean - c_mean, 4),
            }
        )

    return pd.DataFrame(rows)
