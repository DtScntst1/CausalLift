"""Publication-grade charts for uplift curves, ROI policy comparisons, and DML refutation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from causallift.evaluation import qini_curve_general


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def plot_qini_curves(
    y_true: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    scores_by_model: dict[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Plot generalized Qini cumulative incremental revenue curves vs random targeting."""
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)

    palette = {
        "T-Learner (LightGBM)": "#0F766E",
        "X-Learner (LightGBM)": "#2563EB",
        "S-Learner (LightGBM)": "#7C3AED",
        "CausalForestDML (Honest)": "#D97706",
        "LinearDML (Orthogonal FWL)": "#64748B",
        "Naive Predictive E[Y|X]": "#DC2626",
    }

    last_x = len(y_true)
    last_gain = 0.0
    for name, score in scores_by_model.items():
        x_vals, y_vals = qini_curve_general(y_true, score, treatment)
        pct_targeted = (x_vals / len(y_true)) * 100.0
        last_gain = float(y_vals[-1])
        is_naive = name.startswith("Naive")
        ax.plot(
            pct_targeted,
            y_vals,
            label=name,
            color=palette.get(name, "#334155"),
            linewidth=2.4 if name.startswith("T-Learner") else 1.8,
            linestyle="--" if is_naive else "-",
        )

    ax.plot(
        [0.0, 100.0],
        [0.0, last_gain],
        color="#111827",
        linestyle=":",
        linewidth=1.5,
        label="Random Targeting Baseline",
    )

    ax.set_title("Generalized Qini Curves — Incremental Revenue ($) on Held-Out RCT (n=12,784)")
    ax.set_xlabel("Share of Customers Targeted (%)")
    ax.set_ylabel("Cumulative Incremental Spend ($)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def _fmt_dollars(val: float, decimals: int = 0) -> str:
    if abs(val) < 0.5 * (10 ** -decimals):
        val = 0.0
    sign = "-" if val < 0 else ""
    return f"{sign}${abs(val):,.{decimals}f}"


def plot_policy_roi_comparison(
    policy_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Realized Net Profit ($) Under $1,200 Budget Cap",
) -> Path:
    """Plot realized net profit and ROI% across competing targeting policies."""
    _apply_clean_style()
    ordered = policy_df.sort_values("realized_net_profit", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    colors = []
    for _, row in ordered.iterrows():
        pol = str(row["policy"])
        if float(row["realized_net_profit"]) < 0:
            colors.append("#EF4444")
        elif "T-Learner" in pol:
            colors.append("#0F766E")
        elif "Naive" in pol or "Blanket" in pol:
            colors.append("#94A3B8")
        else:
            colors.append("#2563EB")

    bars = ax.barh(ordered["policy"], ordered["realized_net_profit"], color=colors, height=0.58)
    ax.axvline(0.0, color="#111827", linewidth=1.1)

    min_v = float(ordered["realized_net_profit"].min())
    max_v = float(ordered["realized_net_profit"].max())
    span = max(max_v - min_v, 200.0)
    ax.set_xlim(min(min_v, 0.0) - 0.45 * span, max(max_v, 0.0) + 0.36 * span)

    for bar, (_, row) in zip(bars, ordered.iterrows()):
        val = float(row["realized_net_profit"])
        roi = float(row["roi_pct"])
        label = f"{_fmt_dollars(val, 0)} ({roi:+.1f}% ROI)"
        offset = 0.018 * span if val >= 0 else -0.018 * span
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2.0, label, va="center", ha=ha, fontsize=8.5, fontweight="bold")

    ax.set_title(title, pad=12)
    ax.set_xlabel("Realized Counterfactual Net Profit ($)")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_dml_refutation_summary(
    true_ate: float,
    ref_summary: dict[str, float],
    output_path: str | Path,
) -> Path:
    """Plot observational selection bias recovery via DML and DoWhy refutation checks."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=160)

    # Panel 1: Selection Bias vs DML recovery
    labels_1 = ["True Causal ATE", "DoWhy + LinearDML", "Naive Difference\n(Selection Bias)"]
    vals_1 = [true_ate, ref_summary["dml_ate"], ref_summary["naive_biased_ate"]]
    colors_1 = ["#111827", "#0F766E", "#DC2626"]
    bars_1 = ax1.bar(labels_1, vals_1, color=colors_1, width=0.55)
    ax1.set_ylim(0, max(vals_1) * 1.18)
    for b, v in zip(bars_1, vals_1):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.35, _fmt_dollars(v, 2), ha="center", va="bottom", fontweight="bold")
    ax1.set_title("Observational Debiasing (Frisch-Waugh-Lovell)")
    ax1.set_ylabel("Estimated ATE ($)")

    # Panel 2: DoWhy Refutation Robustness
    labels_2 = ["DML ATE", "Random\nCommon Cause", "Data Subset\n(80%)", "Placebo\nTreatment"]
    vals_2 = [
        ref_summary["dml_ate"],
        ref_summary["refute_random_common_cause"],
        ref_summary["refute_data_subset"],
        ref_summary["refute_placebo_treatment"],
    ]
    colors_2 = ["#0F766E", "#2563EB", "#2563EB", "#64748B"]
    bars_2 = ax2.bar(labels_2, vals_2, color=colors_2, width=0.55)
    ax2.axhline(true_ate, color="#111827", linestyle="--", linewidth=1.2, label=f"True ATE ({_fmt_dollars(true_ate, 2)})")
    ax2.axhline(0.0, color="#64748B", linewidth=0.9)
    ax2.set_ylim(min(min(vals_2), 0.0) - 0.55, max(vals_2) * 1.25)
    for b, v in zip(bars_2, vals_2):
        y_pos = v + 0.12 if v >= 0 else v - 0.25
        ax2.text(b.get_x() + b.get_width() / 2.0, y_pos, _fmt_dollars(v, 2), ha="center", va="bottom", fontweight="bold")
    ax2.set_title("DoWhy Causal Refutation Suite")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out
