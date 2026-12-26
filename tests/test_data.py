"""Unit tests for data validation, leakage guards, and covariate balance checks."""

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from causallift.data import (
    HILLSTROM_SCHEMA,
    POST_TREATMENT_COLS,
    check_covariate_balance,
    compute_smd,
    prepare_binary_experiment,
)


def _sample_valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recency": [2, 6, 4, 8],
            "history_segment": ["1) $0 - $100", "2) $100 - $200", "1) $0 - $100", "3) $200 - $350"],
            "history": [45.0, 150.0, 80.0, 260.0],
            "mens": [1, 0, 1, 0],
            "womens": [0, 1, 1, 1],
            "zip_code": ["Urban", "Rural", "Surburban", "Urban"],
            "newbie": [0, 1, 0, 1],
            "channel": ["Web", "Phone", "Multichannel", "Web"],
            "segment": ["Mens E-Mail", "No E-Mail", "Mens E-Mail", "No E-Mail"],
            "visit": [1, 0, 0, 0],
            "conversion": [1, 0, 0, 0],
            "spend": [55.0, 0.0, 0.0, 0.0],
        }
    )


def test_compute_smd_handles_known_values_and_zero_variance() -> None:
    treated = pd.Series([2.0, 4.0, 6.0])
    control = pd.Series([1.0, 3.0, 5.0])
    # Both have sample variance 4.0 -> pooled std = 2.0, mean diff = 1.0 -> SMD = 0.5
    assert compute_smd(treated, control) == pytest.approx(0.5)

    zeros_t = pd.Series([1.0, 1.0, 1.0])
    zeros_c = pd.Series([1.0, 1.0, 1.0])
    assert compute_smd(zeros_t, zeros_c) == 0.0


def test_prepare_binary_experiment_prevents_post_treatment_leakage() -> None:
    df = _sample_valid_df()
    X, t, y = prepare_binary_experiment(df, treatment_arm="Mens E-Mail", control_arm="No E-Mail", target_col="spend")

    assert len(X) == 4
    assert list(t) == [1, 0, 1, 0]
    assert list(y) == [55.0, 0.0, 0.0, 0.0]
    for leaky_col in POST_TREATMENT_COLS:
        assert leaky_col not in X.columns


def test_check_covariate_balance_flags_confounded_feature() -> None:
    rng = np.random.default_rng(42)
    n = 200
    treatment = pd.Series([1] * 100 + [0] * 100)
    X = pd.DataFrame(
        {
            "balanced_col": rng.normal(0.0, 1.0, size=n),
            "confounded_col": np.concatenate([rng.normal(5.0, 1.0, 100), rng.normal(0.0, 1.0, 100)]),
        }
    )
    report = check_covariate_balance(X, treatment, threshold=0.1)
    by_feat = report.set_index("feature")
    assert bool(by_feat.loc["confounded_col", "is_balanced"]) is False
    assert by_feat.loc["confounded_col", "abs_smd"] > 1.0


def test_hillstrom_schema_rejects_negative_spend() -> None:
    df = _sample_valid_df()
    df.loc[0, "spend"] = -10.0
    with pytest.raises(pandera.errors.SchemaError):
        HILLSTROM_SCHEMA.validate(df)
