"""Unit tests for unit economics, ROI budget optimization, and MLflow logging."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causallift.optimizer import (
    CampaignEconomics,
    compute_expected_net_profit,
    evaluate_targeting_policy,
    select_optimal_targets,
)
from causallift.tracking import log_benchmark_to_mlflow


def test_select_optimal_targets_never_targets_negative_profit_even_with_spare_budget() -> None:
    econ = CampaignEconomics(margin=0.5, contact_cost=1.0, max_budget=100.0)
    # Break-even tau_spend is 1.0 / 0.5 = 2.0
    tau_spend = np.array([6.0, 2.5, 2.0, 1.0, -3.0])
    net_profit = compute_expected_net_profit(tau_spend, econ)
    assert list(net_profit) == pytest.approx([2.0, 0.25, 0.0, -0.5, -2.5])

    selected = select_optimal_targets(tau_spend, econ)
    assert list(selected) == [True, True, False, False, False]


def test_select_optimal_targets_respects_budget_cap_and_ranks_highest_profit_first() -> None:
    econ = CampaignEconomics(margin=0.4, contact_cost=0.5, max_budget=1.1)
    # Budget 1.1 / cost 0.5 -> at most 2 targets, choosing highest tau_spend (indices 2 and 0).
    tau_spend = np.array([4.0, 2.0, 7.0, 3.0])
    selected = select_optimal_targets(tau_spend, econ)
    assert list(selected) == [True, False, True, False]


def test_evaluate_targeting_policy_and_mlflow_logging(tmp_path: Path) -> None:
    y = np.array([10.0, 0.0, 12.0, 0.0])
    t = np.array([1, 0, 1, 0])
    mask = np.array([True, True, False, False])
    econ = CampaignEconomics(margin=0.5, contact_cost=1.0)

    res = evaluate_targeting_policy(y, t, mask, econ, "Test Policy")
    # Targeted 2 users: treated mean 10.0, control mean 0.0 -> uplift 10.0
    # Gross profit = 2 * 0.5 * 10 = 10.0, cost = 2.0, net = 8.0, ROI = 400%
    assert res["n_targeted"] == 2
    assert res["realized_net_profit"] == pytest.approx(8.0)
    assert res["roi_pct"] == pytest.approx(400.0)

    eval_df = pd.DataFrame(
        [{"model": "Test", "qini_auc": 0.15, "uplift_at_20pct": 2.0, "uplift_at_40pct": 1.5}]
    )
    policy_df = pd.DataFrame([res])
    db_path = tmp_path / "mlflow.db"
    run_ids = log_benchmark_to_mlflow(
        eval_df,
        policy_df,
        experiment_name="test-exp",
        tracking_db=db_path,
        params={"margin": 0.5},
    )
    assert len(run_ids) == 1
    assert db_path.exists()
