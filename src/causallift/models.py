"""Baseline predictive and causal meta-learner models for uplift estimation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from econml.metalearners import SLearner, TLearner, XLearner
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression


def make_base_regressor(random_state: int = 42) -> LGBMRegressor:
    """Create a regularized LightGBM regressor suited for noisy treatment outcomes."""
    return LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        verbose=-1,
        n_jobs=1,
    )


class NaivePredictiveBaseline(BaseEstimator):
    """Standard ML baseline predicting E[Y | X] without modeling treatment effects.

    Used to benchmark why targeting high-baseline spenders ('Sure Things') wastes
    campaign budget compared to true CATE / uplift estimators.
    """

    def __init__(self, estimator: BaseEstimator | None = None) -> None:
        self.estimator = estimator if estimator is not None else make_base_regressor()

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "NaivePredictiveBaseline":
        self.estimator.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(X), dtype=float)


@dataclass
class UpliftBenchmarkModels:
    """Container holding fitted baseline and causal meta-learner estimators."""

    naive_predictive: NaivePredictiveBaseline
    s_learner: SLearner
    t_learner: TLearner
    x_learner: XLearner


def fit_meta_learners(
    X_train: pd.DataFrame,
    t_train: pd.Series,
    y_train: pd.Series,
    random_state: int = 42,
) -> UpliftBenchmarkModels:
    """Fit a naive predictive baseline alongside S-, T-, and X-Learner models."""
    X_arr = np.asarray(X_train, dtype=float)
    t_arr = np.asarray(t_train, dtype=int)
    y_arr = np.asarray(y_train, dtype=float)

    naive = NaivePredictiveBaseline(make_base_regressor(random_state)).fit(X_arr, y_arr)

    s_learner = SLearner(overall_model=make_base_regressor(random_state))
    s_learner.fit(y_arr, t_arr, X=X_arr)

    t_learner = TLearner(models=make_base_regressor(random_state))
    t_learner.fit(y_arr, t_arr, X=X_arr)

    x_learner = XLearner(
        models=make_base_regressor(random_state),
        cate_models=make_base_regressor(random_state),
        propensity_model=LogisticRegression(max_iter=1000, random_state=random_state),
    )
    x_learner.fit(y_arr, t_arr, X=X_arr)

    return UpliftBenchmarkModels(
        naive_predictive=naive,
        s_learner=s_learner,
        t_learner=t_learner,
        x_learner=x_learner,
    )


def predict_uplift_scores(
    models: UpliftBenchmarkModels,
    X_eval: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Generate targeting scores on held-out features for every benchmarked model."""
    X_arr = np.asarray(X_eval, dtype=float)
    return {
        "Naive Predictive E[Y|X]": models.naive_predictive.predict(X_arr),
        "S-Learner (LightGBM)": np.asarray(models.s_learner.effect(X_arr), dtype=float),
        "T-Learner (LightGBM)": np.asarray(models.t_learner.effect(X_arr), dtype=float),
        "X-Learner (LightGBM)": np.asarray(models.x_learner.effect(X_arr), dtype=float),
    }
