"""Budget-constrained ROI targeting optimization and counterfactual policy evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CampaignEconomics:
    """Unit economics governing campaign targeting decisions."""

    margin: float = 0.40
    contact_cost: float = 0.25
    max_budget: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.margin <= 1.0:
            raise ValueError(f"margin must be in (0, 1], got {self.margin}")
        if self.contact_cost < 0.0:
            raise ValueError(f"contact_cost must be non-negative, got {self.contact_cost}")
        if self.max_budget is not None and self.max_budget < 0.0:
            raise ValueError(f"max_budget must be non-negative, got {self.max_budget}")


def compute_expected_net_profit(
    predicted_tau_spend: np.ndarray,
    economics: CampaignEconomics,
) -> np.ndarray:
    """Compute expected incremental net profit per customer: margin * tau_spend - cost."""
    tau = np.asarray(predicted_tau_spend, dtype=float)
    return economics.margin * tau - economics.contact_cost


def select_optimal_targets(
    predicted_tau_spend: np.ndarray,
    economics: CampaignEconomics,
) -> np.ndarray:
    """Select customers to target by maximizing expected net profit under budget limits.

    Customers with non-positive expected net profit are never targeted even if unused
    budget remains.
    """
    net_profit = compute_expected_net_profit(predicted_tau_spend, economics)
    n = len(net_profit)
    selected = np.zeros(n, dtype=bool)

    profitable_idx = np.where(net_profit > 0.0)[0]
    if len(profitable_idx) == 0:
        return selected

    ranked_profitable = profitable_idx[np.argsort(net_profit[profitable_idx])[::-1]]
    if economics.max_budget is not None:
        if economics.contact_cost == 0.0:
            max_targets = len(ranked_profitable)
        else:
            max_targets = int(np.floor(economics.max_budget / economics.contact_cost))
        ranked_profitable = ranked_profitable[:max_targets]

    selected[ranked_profitable] = True
    return selected


def evaluate_targeting_policy(
    y_spend: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    target_mask: np.ndarray,
    economics: CampaignEconomics,
    policy_name: str,
) -> dict[str, float | int | str]:
    """Evaluate realized empirical incremental profit & ROI of a targeting mask on RCT test data."""
    y_arr = np.asarray(y_spend, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    mask = np.asarray(target_mask, dtype=bool)

    n_targeted = int(mask.sum())
    target_rate = n_targeted / len(y_arr) if len(y_arr) else 0.0
    total_cost = n_targeted * economics.contact_cost

    if n_targeted == 0:
        return {
            "policy": policy_name,
            "n_targeted": 0,
            "target_rate_pct": 0.0,
            "emp_uplift_per_user": 0.0,
            "total_cost": 0.0,
            "realized_inc_gross_profit": 0.0,
            "realized_net_profit": 0.0,
            "roi_pct": 0.0,
        }

    y_sel = y_arr[mask]
    t_sel = t_arr[mask]
    treated_vals = y_sel[t_sel == 1]
    control_vals = y_sel[t_sel == 0]

    if len(treated_vals) == 0 or len(control_vals) == 0:
        emp_uplift = 0.0
    else:
        emp_uplift = float(treated_vals.mean() - control_vals.mean())

    inc_gross_profit = n_targeted * economics.margin * emp_uplift
    net_profit = inc_gross_profit - total_cost
    roi_pct = (net_profit / total_cost * 100.0) if total_cost > 0.0 else 0.0

    return {
        "policy": policy_name,
        "n_targeted": n_targeted,
        "target_rate_pct": round(target_rate * 100.0, 2),
        "emp_uplift_per_user": round(emp_uplift, 4),
        "total_cost": round(total_cost, 2),
        "realized_inc_gross_profit": round(inc_gross_profit, 2),
        "realized_net_profit": round(net_profit, 2),
        "roi_pct": round(roi_pct, 1),
    }


def benchmark_targeting_policies(
    y_spend: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    scores_by_model: dict[str, np.ndarray],
    economics: CampaignEconomics,
) -> pd.DataFrame:
    """Compare Target-All, Naive Predictive Top-K, and CausalLift profit-optimal policies."""
    n = len(y_spend)
    rows = [
        evaluate_targeting_policy(
            y_spend, treatment, np.ones(n, dtype=bool), economics, "Blanket Campaign (Target All 100%)"
        )
    ]

    for name, score in scores_by_model.items():
        if name.startswith("Naive Predictive"):
            # Naive baseline predicts baseline spend E[Y|X] rather than tau(X),
            # so it cannot filter by tau > cost/margin; simulate targeting top-K up to budget.
            k = (
                int(np.floor(economics.max_budget / economics.contact_cost))
                if economics.max_budget is not None and economics.contact_cost > 0
                else max(1, int(round(n * 0.4)))
            )
            top_idx = np.argsort(score)[::-1][: min(k, n)]
            mask = np.zeros(n, dtype=bool)
            mask[top_idx] = True
            label = f"{name} (Top {len(top_idx)})"
        else:
            mask = select_optimal_targets(score, economics)
            label = f"{name} (ROI-Optimal)"

        rows.append(evaluate_targeting_policy(y_spend, treatment, mask, economics, label))

    return pd.DataFrame(rows).sort_values("realized_net_profit", ascending=False).reset_index(drop=True)
