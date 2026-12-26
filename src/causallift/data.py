"""Data loading, schema validation, and covariate balance diagnostics for CausalLift."""

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from sklift.datasets import fetch_hillstrom

PRE_TREATMENT_NUM_COLS = ["recency", "history", "mens", "womens", "newbie"]
PRE_TREATMENT_CAT_COLS = ["zip_code", "channel"]
POST_TREATMENT_COLS = ["visit", "conversion", "spend", "segment"]

HILLSTROM_SCHEMA = pa.DataFrameSchema(
    columns={
        "recency": pa.Column(int, pa.Check.between(1, 12), nullable=False),
        "history_segment": pa.Column(str, nullable=False),
        "history": pa.Column(float, pa.Check.greater_than_or_equal_to(0.0), nullable=False),
        "mens": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "womens": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "zip_code": pa.Column(
            str, pa.Check.isin(["Rural", "Surburban", "Urban"]), nullable=False
        ),
        "newbie": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "channel": pa.Column(
            str, pa.Check.isin(["Multichannel", "Phone", "Web"]), nullable=False
        ),
        "segment": pa.Column(
            str,
            pa.Check.isin(["Mens E-Mail", "Womens E-Mail", "No E-Mail"]),
            nullable=False,
        ),
        "visit": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "conversion": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "spend": pa.Column(float, pa.Check.greater_than_or_equal_to(0.0), nullable=False),
    },
    strict=True,
)


def load_hillstrom_data(
    data_home: str | Path = Path("data/raw"),
    validate: bool = True,
) -> pd.DataFrame:
    """Load the 64k-row Hillstrom email campaign RCT dataset and validate its schema."""
    dataset = fetch_hillstrom(target_col="all", data_home=str(data_home))
    df = dataset.data.copy()
    df["segment"] = dataset.treatment
    df[["visit", "conversion", "spend"]] = dataset.target

    if validate:
        df = HILLSTROM_SCHEMA.validate(df)
    return df


def prepare_binary_experiment(
    df: pd.DataFrame,
    treatment_arm: str = "Mens E-Mail",
    control_arm: str = "No E-Mail",
    target_col: str = "spend",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Filter a two-arm RCT comparison and isolate leak-free pre-treatment features."""
    if target_col not in {"visit", "conversion", "spend"}:
        raise ValueError(f"Unsupported target column: {target_col}")

    subset = df[df["segment"].isin([treatment_arm, control_arm])].copy()
    treatment = (subset["segment"] == treatment_arm).astype(int)
    treatment.name = "treatment"
    outcome = subset[target_col].astype(float)
    outcome.name = target_col

    raw_features = subset[PRE_TREATMENT_NUM_COLS + PRE_TREATMENT_CAT_COLS]
    X = pd.get_dummies(raw_features, columns=PRE_TREATMENT_CAT_COLS, dtype=float)
    for col in PRE_TREATMENT_NUM_COLS:
        X[col] = X[col].astype(float)

    return X.reset_index(drop=True), treatment.reset_index(drop=True), outcome.reset_index(drop=True)


def compute_smd(treated: pd.Series, control: pd.Series) -> float:
    """Compute the Standardized Mean Difference (SMD) between treated and control values."""
    mean_diff = float(treated.mean() - control.mean())
    pooled_var = (float(treated.var(ddof=1)) + float(control.var(ddof=1))) / 2.0
    if pooled_var <= 0.0 or np.isnan(pooled_var):
        return 0.0
    return float(mean_diff / np.sqrt(pooled_var))


def check_covariate_balance(
    X: pd.DataFrame,
    treatment: pd.Series,
    threshold: float = 0.1,
) -> pd.DataFrame:
    """Check covariate balance across treatment arms using |SMD| < threshold."""
    treated_mask = treatment == 1
    control_mask = treatment == 0

    rows = []
    for col in X.columns:
        t_vals = X.loc[treated_mask, col]
        c_vals = X.loc[control_mask, col]
        smd = compute_smd(t_vals, c_vals)
        rows.append(
            {
                "feature": col,
                "treated_mean": round(float(t_vals.mean()), 4),
                "control_mean": round(float(c_vals.mean()), 4),
                "smd": round(smd, 4),
                "abs_smd": round(abs(smd), 4),
                "is_balanced": abs(smd) < threshold,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("abs_smd", ascending=False)
        .reset_index(drop=True)
    )
