"""Unit tests for uplift meta-learners and generalized Qini/decile evaluation."""

import numpy as np
import pandas as pd
import pytest
from sklift.metrics import qini_auc_score as sklift_qini_auc_score

from causallift.evaluation import (
    compute_uplift_by_decile,
    evaluate_uplift_scores,
    qini_auc_general,
)
from causallift.models import fit_meta_learners, predict_uplift_scores


def _synthetic_heterogeneous_rct(n: int = 2000, seed: int = 7) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, 0.5, size=n)

    # High baseline spenders have x1 > 0 ("Sure Things"), while persuadables have x0 > 0.
    baseline = 10.0 + 6.0 * (x1 > 0).astype(float)
    true_tau = 4.0 * (x0 > 0).astype(float) - 2.0 * (x0 <= 0).astype(float)
    y = baseline + t * true_tau + rng.normal(0.0, 0.5, size=n)

    X = pd.DataFrame({"x0": x0, "x1": x1})
    return X, pd.Series(t, name="treatment"), pd.Series(y, name="spend")


def test_qini_auc_general_matches_sklift_on_binary_targets() -> None:
    rng = np.random.default_rng(123)
    y_bin = rng.binomial(1, 0.3, size=300)
    t_bin = rng.binomial(1, 0.5, size=300)
    scores = rng.normal(0.0, 1.0, size=300)

    expected = float(sklift_qini_auc_score(y_bin, scores, t_bin))
    actual = qini_auc_general(y_bin, scores, t_bin)
    assert actual == pytest.approx(expected, abs=1e-9)


def test_meta_learners_beat_naive_baseline_on_heterogeneous_uplift() -> None:
    X, t, y = _synthetic_heterogeneous_rct(n=2000, seed=7)
    split = 1400
    models = fit_meta_learners(X.iloc[:split], t.iloc[:split], y.iloc[:split], random_state=42)
    scores = predict_uplift_scores(models, X.iloc[split:])

    metrics = evaluate_uplift_scores(y.iloc[split:], t.iloc[split:], scores).set_index("model")
    assert metrics.loc["T-Learner (LightGBM)", "qini_auc"] > metrics.loc["Naive Predictive E[Y|X]", "qini_auc"]
    assert metrics.loc["X-Learner (LightGBM)", "uplift_at_20pct"] > 2.0

    deciles = compute_uplift_by_decile(
        y.iloc[split:], t.iloc[split:], scores["X-Learner (LightGBM)"], n_bins=5
    )
    assert deciles.iloc[0]["empirical_uplift"] > deciles.iloc[-1]["empirical_uplift"]
