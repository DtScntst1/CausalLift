"""End-to-end CausalLift training, evaluation, chart generation, and artifact bundling."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from causallift.causal_dml import (
    fit_dml_models,
    predict_dml_scores_with_ci,
    run_dowhy_dml_and_refutations,
    simulate_confounded_observational,
)
from causallift.data import (
    check_covariate_balance,
    load_hillstrom_data,
    prepare_binary_experiment,
)
from causallift.evaluation import compute_uplift_by_decile, evaluate_uplift_scores
from causallift.models import fit_meta_learners, predict_uplift_scores
from causallift.optimizer import CampaignEconomics, benchmark_targeting_policies
from causallift.tracking import log_benchmark_to_mlflow
from causallift.visualization import (
    plot_dml_refutation_summary,
    plot_policy_roi_comparison,
    plot_qini_curves,
)


def run_full_pipeline(
    project_root: str | Path = Path("."),
    test_size: float = 0.30,
    random_state: int = 42,
) -> dict[str, object]:
    """Run all CausalLift stages, save artifacts/charts, and log benchmark runs to MLflow."""
    root = Path(project_root).resolve()
    data_dir = root / "data" / "raw"
    assets_dir = root / "assets"
    artifacts_dir = root / "artifacts"
    assets_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = load_hillstrom_data(data_home=data_dir)
    X, t, y_spend = prepare_binary_experiment(
        df, treatment_arm="Mens E-Mail", control_arm="No E-Mail", target_col="spend"
    )
    balance_df = check_covariate_balance(X, t)

    X_tr, X_te, t_tr, t_te, y_tr, y_te = train_test_split(
        X, t, y_spend, test_size=test_size, stratify=t, random_state=random_state
    )

    meta_models = fit_meta_learners(X_tr, t_tr, y_tr, random_state=random_state)
    dml_models = fit_dml_models(X_tr, t_tr, y_tr, cv=3, n_trees=200, random_state=random_state)

    scores = predict_uplift_scores(meta_models, X_te)
    dml_scores, cf_intervals = predict_dml_scores_with_ci(dml_models, X_te)
    scores.update(dml_scores)

    eval_df = evaluate_uplift_scores(y_te, t_te, scores)
    t_learner_deciles = compute_uplift_by_decile(
        y_te, t_te, scores["T-Learner (LightGBM)"], n_bins=5
    )

    econ_unconstrained = CampaignEconomics(margin=0.40, contact_cost=0.35, max_budget=None)
    econ_capped = CampaignEconomics(margin=0.40, contact_cost=0.35, max_budget=1200.0)
    policy_unconstrained = benchmark_targeting_policies(y_te, t_te, scores, econ_unconstrained)
    policy_capped = benchmark_targeting_policies(y_te, t_te, scores, econ_capped)

    # Observational selection bias stress test & DoWhy refutation on 8,000 real covariate rows
    X_obs = X.iloc[:8000].copy()
    t_obs, y_obs, true_tau_obs = simulate_confounded_observational(X_obs, random_state=random_state)
    true_obs_ate = round(float(true_tau_obs.mean()), 4)
    obs_ref_summary = run_dowhy_dml_and_refutations(
        X_obs, t_obs, y_obs, num_simulations=3, random_state=random_state
    )

    plot_qini_curves(y_te, t_te, scores, assets_dir / "qini_curves.png")
    plot_policy_roi_comparison(
        policy_capped,
        assets_dir / "roi_policy_comparison.png",
        title="Realized Net Profit ($) — $1,200 Budget Cap (40% Margin, $0.35 Cost)",
    )
    plot_dml_refutation_summary(
        true_obs_ate, obs_ref_summary, assets_dir / "observational_dml_refutation.png"
    )

    mlflow_run_ids = log_benchmark_to_mlflow(
        eval_df,
        policy_capped,
        tracking_db=root / "mlruns" / "mlflow.db",
        params={"margin": 0.40, "contact_cost": 0.35, "max_budget": 1200.0, "test_size": test_size},
    )

    bundle = {
        "feature_columns": list(X.columns),
        "meta_models": meta_models,
        "dml_models": dml_models,
        "balance_df": balance_df,
        "eval_df": eval_df,
        "t_learner_quintiles": t_learner_deciles,
        "policy_unconstrained": policy_unconstrained,
        "policy_capped": policy_capped,
        "X_test": X_te,
        "t_test": t_te,
        "y_test": y_te,
        "scores_test": scores,
        "cf_intervals": cf_intervals,
        "true_obs_ate": true_obs_ate,
        "obs_ref_summary": obs_ref_summary,
    }
    joblib.dump(bundle, artifacts_dir / "causallift_bundle.joblib")

    summary = {
        "n_total": int(len(X)),
        "n_test": int(len(X_te)),
        "max_abs_smd": float(balance_df["abs_smd"].max()),
        "top_qini_model": str(eval_df.iloc[0]["model"]),
        "top_qini_auc": float(eval_df.iloc[0]["qini_auc"]),
        "cf_significant_positive_count": int(cf_intervals["is_significant_positive"].sum()),
        "true_obs_ate": true_obs_ate,
        "obs_ref_summary": obs_ref_summary,
        "mlflow_runs_logged": len(mlflow_run_ids),
    }
    (artifacts_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
