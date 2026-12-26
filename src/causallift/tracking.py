"""Local MLflow experiment tracking for CausalLift uplift and ROI benchmarks."""

from pathlib import Path

import mlflow
import pandas as pd


def log_benchmark_to_mlflow(
    eval_table: pd.DataFrame,
    policy_table: pd.DataFrame,
    experiment_name: str = "causallift-hillstrom-spend",
    tracking_db: str | Path = Path("mlruns/mlflow.db"),
    params: dict[str, object] | None = None,
) -> list[str]:
    """Log uplift metrics and realized policy ROI metrics per model into local SQLite MLflow."""
    db_path = Path(tracking_db).resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    mlflow.set_experiment(experiment_name)

    eval_map = eval_table.set_index("model").to_dict(orient="index")
    run_ids: list[str] = []

    for _, row in policy_table.iterrows():
        policy_label = str(row["policy"])
        with mlflow.start_run(run_name=policy_label) as run:
            if params:
                mlflow.log_params(params)
            mlflow.log_param("policy_name", policy_label)
            mlflow.log_metrics(
                {
                    "n_targeted": float(row["n_targeted"]),
                    "target_rate_pct": float(row["target_rate_pct"]),
                    "emp_uplift_per_user": float(row["emp_uplift_per_user"]),
                    "total_cost": float(row["total_cost"]),
                    "realized_net_profit": float(row["realized_net_profit"]),
                    "roi_pct": float(row["roi_pct"]),
                }
            )
            base_model = next((m for m in eval_map if policy_label.startswith(m)), None)
            if base_model is not None:
                mlflow.log_metrics(
                    {
                        "qini_auc": float(eval_map[base_model]["qini_auc"]),
                        "uplift_at_20pct": float(eval_map[base_model]["uplift_at_20pct"]),
                        "uplift_at_40pct": float(eval_map[base_model]["uplift_at_40pct"]),
                    }
                )
            run_ids.append(run.info.run_id)

    return run_ids
