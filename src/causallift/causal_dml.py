"""Double Machine Learning (DML), Causal Forest, and DoWhy refutation workflows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from dowhy import CausalModel
from econml.dml import CausalForestDML, LinearDML
from lightgbm import LGBMClassifier

from causallift.models import make_base_regressor


def make_base_classifier(random_state: int = 42) -> LGBMClassifier:
    """Create a regularized LightGBM classifier for propensity score estimation e(X)."""
    return LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        verbose=-1,
        n_jobs=1,
    )


def _full_rank_features(X: pd.DataFrame) -> pd.DataFrame:
    """Drop one reference dummy per categorical group to avoid the OLS dummy trap."""
    drop_cols = [c for c in ("zip_code_Rural", "channel_Multichannel") if c in X.columns]
    return X.drop(columns=drop_cols) if drop_cols else X


@dataclass
class DmlModels:
    """Container holding fitted LinearDML and CausalForestDML estimators."""

    linear_dml: LinearDML
    causal_forest: CausalForestDML


def fit_dml_models(
    X_train: pd.DataFrame,
    t_train: pd.Series,
    y_train: pd.Series,
    cv: int = 3,
    n_trees: int = 200,
    random_state: int = 42,
) -> DmlModels:
    """Fit cross-fitted LinearDML and honest CausalForestDML estimators."""
    X_arr = np.asarray(X_train, dtype=float)
    X_lin_arr = np.asarray(_full_rank_features(X_train), dtype=float)
    t_arr = np.asarray(t_train, dtype=int)
    y_arr = np.asarray(y_train, dtype=float)

    linear_dml = LinearDML(
        model_y=make_base_regressor(random_state),
        model_t=make_base_classifier(random_state),
        discrete_treatment=True,
        cv=cv,
        random_state=random_state,
    )
    linear_dml.fit(y_arr, t_arr, X=X_lin_arr)

    causal_forest = CausalForestDML(
        model_y=make_base_regressor(random_state),
        model_t=make_base_classifier(random_state),
        discrete_treatment=True,
        cv=cv,
        n_estimators=n_trees,
        min_samples_leaf=15,
        honest=True,
        n_jobs=1,
        random_state=random_state,
    )
    causal_forest.fit(y_arr, t_arr, X=X_arr)

    return DmlModels(linear_dml=linear_dml, causal_forest=causal_forest)


def predict_dml_scores_with_ci(
    models: DmlModels,
    X_eval: pd.DataFrame,
    alpha: float = 0.05,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Predict CATE point estimates and CausalForest confidence intervals."""
    X_arr = np.asarray(X_eval, dtype=float)
    X_lin_arr = np.asarray(_full_rank_features(X_eval), dtype=float)
    linear_tau = np.asarray(models.linear_dml.effect(X_lin_arr), dtype=float)
    cf_tau = np.asarray(models.causal_forest.effect(X_arr), dtype=float)
    lb, ub = models.causal_forest.effect_interval(X_arr, alpha=alpha)

    scores = {
        "LinearDML (Orthogonal FWL)": linear_tau,
        "CausalForestDML (Honest)": cf_tau,
    }
    intervals = pd.DataFrame(
        {
            "cf_cate": cf_tau,
            "ci_lower": np.asarray(lb, dtype=float),
            "ci_upper": np.asarray(ub, dtype=float),
            "is_significant_positive": np.asarray(lb, dtype=float) > 0.0,
        }
    )
    return scores, intervals


def simulate_confounded_observational(
    X: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Inject realistic selection bias onto real covariates for DML validation.

    High-history and recent buyers are disproportionately assigned treatment (VIP bias),
    causing naive treated-minus-control comparisons to severely overestimate ATE.
    """
    rng = np.random.default_rng(random_state)
    history_z = (X["history"].to_numpy() - X["history"].mean()) / (X["history"].std() + 1e-8)
    recency_z = (X["recency"].to_numpy() - X["recency"].mean()) / (X["recency"].std() + 1e-8)

    # Strong selection into treatment while enforcing Positivity/Overlap (0.08 <= e(X) <= 0.92).
    logits = -0.3 + 1.4 * history_z - 0.9 * recency_z
    propensity = np.clip(1.0 / (1.0 + np.exp(-logits)), 0.08, 0.92)
    treatment = rng.binomial(1, propensity)

    # Baseline spend depends heavily on the same VIP covariates (confounding).
    baseline_spend = 15.0 + 10.0 * np.maximum(history_z, -1.0) - 3.5 * recency_z
    # True heterogeneous causal effect: newcomers and moderate-history users benefit most;
    # very high recency / VIPs show weaker or slightly negative response.
    true_tau = 2.5 - 0.8 * history_z + 1.2 * X["newbie"].to_numpy() - 0.6 * recency_z
    outcome = baseline_spend + treatment * true_tau + rng.normal(0.0, 1.5, size=len(X))

    return (
        pd.Series(treatment, index=X.index, name="treatment"),
        pd.Series(outcome, index=X.index, name="spend"),
        true_tau,
    )


def run_dowhy_dml_and_refutations(
    X: pd.DataFrame,
    treatment: pd.Series,
    outcome: pd.Series,
    num_simulations: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Estimate ATE via DoWhy + EconML LinearDML and run causal refutation checks."""
    X_clean = _full_rank_features(X)
    feature_cols = list(X_clean.columns)
    data = X_clean.copy()
    data["treatment"] = np.asarray(treatment, dtype=int)
    data["outcome"] = np.asarray(outcome, dtype=float)

    causal_model = CausalModel(
        data=data,
        treatment="treatment",
        outcome="outcome",
        common_causes=feature_cols,
    )
    identified = causal_model.identify_effect(proceed_when_unidentifiable=True)
    estimate = causal_model.estimate_effect(
        identified,
        method_name="backdoor.econml.dml.LinearDML",
        method_params={
            "init_params": {
                "model_y": make_base_regressor(random_state),
                "model_t": make_base_classifier(random_state),
                "discrete_treatment": True,
                "cv": 3,
                "random_state": random_state,
            },
            "fit_params": {},
        },
    )

    ref_rcc = causal_model.refute_estimate(
        identified,
        estimate,
        method_name="random_common_cause",
        num_simulations=num_simulations,
    )
    ref_placebo = causal_model.refute_estimate(
        identified,
        estimate,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=num_simulations,
    )
    ref_subset = causal_model.refute_estimate(
        identified,
        estimate,
        method_name="data_subset_refuter",
        subset_fraction=0.8,
        num_simulations=num_simulations,
    )

    naive_ate = float(outcome[treatment == 1].mean() - outcome[treatment == 0].mean())
    return {
        "naive_biased_ate": round(naive_ate, 4),
        "dml_ate": round(float(estimate.value), 4),
        "refute_random_common_cause": round(float(ref_rcc.new_effect), 4),
        "refute_placebo_treatment": round(float(ref_placebo.new_effect), 4),
        "refute_data_subset": round(float(ref_subset.new_effect), 4),
    }
