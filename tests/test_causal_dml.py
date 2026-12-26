"""Unit tests for Double Machine Learning, CausalForestDML, and DoWhy refutations."""

import numpy as np
import pandas as pd

from causallift.causal_dml import (
    fit_dml_models,
    predict_dml_scores_with_ci,
    run_dowhy_dml_and_refutations,
    simulate_confounded_observational,
)


def _mock_covariates(n: int = 1200, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "history": rng.gamma(shape=2.0, scale=120.0, size=n),
            "recency": rng.integers(1, 13, size=n).astype(float),
            "newbie": rng.binomial(1, 0.5, size=n).astype(float),
        }
    )


def test_dml_recovers_true_ate_and_passes_dowhy_refutations() -> None:
    X = _mock_covariates(n=1200, seed=11)
    t, y, true_tau = simulate_confounded_observational(X, random_state=42)
    true_ate = float(true_tau.mean())

    summary = run_dowhy_dml_and_refutations(X, t, y, num_simulations=3, random_state=42)

    # Naive ATE suffers massive positive selection bias (> +5 over true ATE).
    assert abs(summary["naive_biased_ate"] - true_ate) > 4.0
    # DML strips out confounding and recovers true ATE closely.
    assert abs(summary["dml_ate"] - true_ate) < 0.75
    # Placebo permutation must collapse treatment effect near zero.
    assert abs(summary["refute_placebo_treatment"]) < 0.5
    # Random common cause and 80% subset refuters must remain close to DML ATE.
    assert abs(summary["refute_random_common_cause"] - summary["dml_ate"]) < 0.5
    assert abs(summary["refute_data_subset"] - summary["dml_ate"]) < 0.5


def test_causal_forest_returns_valid_confidence_intervals() -> None:
    X = _mock_covariates(n=2400, seed=19)
    t, y, true_tau = simulate_confounded_observational(X, random_state=7)

    models = fit_dml_models(X.iloc[:2000], t.iloc[:2000], y.iloc[:2000], cv=2, n_trees=100, random_state=42)
    scores, intervals = predict_dml_scores_with_ci(models, X.iloc[2000:])

    assert len(scores["CausalForestDML (Honest)"]) == 400
    assert (intervals["ci_lower"] <= intervals["cf_cate"]).all()
    assert (intervals["cf_cate"] <= intervals["ci_upper"]).all()
    # Both LinearDML and honest CausalForestDML should track heterogeneous true CATE.
    corr_lin = float(np.corrcoef(scores["LinearDML (Orthogonal FWL)"], true_tau[2000:])[0, 1])
    corr_cf = float(np.corrcoef(scores["CausalForestDML (Honest)"], true_tau[2000:])[0, 1])
    assert corr_lin > 0.75
    assert corr_cf > 0.45
