"""Unit tests for visualization artifact generation and pipeline helpers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from causallift.visualization import (
    plot_dml_refutation_summary,
    plot_policy_roi_comparison,
    plot_qini_curves,
)


def test_visualization_exports_valid_png_charts(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    y = rng.exponential(1.0, size=100)
    t = rng.binomial(1, 0.5, size=100)
    scores = {
        "T-Learner (LightGBM)": rng.normal(1.0, 0.5, size=100),
        "Naive Predictive E[Y|X]": rng.normal(0.5, 0.5, size=100),
    }
    qini_path = plot_qini_curves(y, t, scores, tmp_path / "qini.png")
    assert qini_path.exists() and qini_path.stat().st_size > 1000

    pol_df = pd.DataFrame(
        [
            {"policy": "T-Learner (LightGBM) (ROI-Optimal)", "realized_net_profit": 1025.8, "roi_pct": 85.5},
            {"policy": "Naive Predictive E[Y|X] (Top 3428)", "realized_net_profit": 174.0, "roi_pct": 14.5},
            {"policy": "S-Learner (LightGBM) (ROI-Optimal)", "realized_net_profit": -384.6, "roi_pct": -32.1},
        ]
    )
    roi_path = plot_policy_roi_comparison(pol_df, tmp_path / "roi.png")
    assert roi_path.exists() and roi_path.stat().st_size > 1000

    ref_path = plot_dml_refutation_summary(
        3.10,
        {
            "naive_biased_ate": 14.55,
            "dml_ate": 3.20,
            "refute_random_common_cause": 3.18,
            "refute_data_subset": 3.22,
            "refute_placebo_treatment": 0.00,
        },
        tmp_path / "refute.png",
    )
    assert ref_path.exists() and ref_path.stat().st_size > 1000


def test_streamlit_app_renders_without_errors() -> None:
    root = Path(__file__).resolve().parents[1]
    bundle_path = root / "artifacts" / "causallift_bundle.joblib"
    if not bundle_path.exists():
        pytest.skip("Prebuilt bundle not present in CI")
    at = AppTest.from_file(str(root / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 8
