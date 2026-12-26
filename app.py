"""Interactive Streamlit Causal ROI Policy Simulator & Uplift Workbench."""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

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

st.set_page_config(
    page_title="CausalLift | Causal Inference & Uplift ROI Engine",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading CausalLift models and 64k Hillstrom RCT data...")
def load_or_build_bundle() -> dict[str, object]:
    bundle_path = ROOT / "artifacts" / "causallift_bundle.joblib"
    if bundle_path.exists():
        return joblib.load(bundle_path)

    df = load_hillstrom_data(data_home=ROOT / "data" / "raw")
    X, t, y_spend = prepare_binary_experiment(
        df, treatment_arm="Mens E-Mail", control_arm="No E-Mail", target_col="spend"
    )
    balance_df = check_covariate_balance(X, t)
    X_tr, X_te, t_tr, t_te, y_tr, y_te = train_test_split(
        X, t, y_spend, test_size=0.30, stratify=t, random_state=42
    )
    meta_models = fit_meta_learners(X_tr, t_tr, y_tr, random_state=42)
    dml_models = fit_dml_models(X_tr, t_tr, y_tr, cv=3, n_trees=150, random_state=42)

    scores = predict_uplift_scores(meta_models, X_te)
    dml_scores, cf_intervals = predict_dml_scores_with_ci(dml_models, X_te)
    scores.update(dml_scores)

    eval_df = evaluate_uplift_scores(y_te, t_te, scores)
    t_quintiles = compute_uplift_by_decile(y_te, t_te, scores["T-Learner (LightGBM)"], n_bins=5)

    X_obs = X.iloc[:8000].copy()
    t_obs, y_obs, true_tau_obs = simulate_confounded_observational(X_obs, random_state=42)
    true_obs_ate = round(float(true_tau_obs.mean()), 4)
    obs_ref = run_dowhy_dml_and_refutations(X_obs, t_obs, y_obs, num_simulations=3, random_state=42)

    return {
        "feature_columns": list(X.columns),
        "meta_models": meta_models,
        "dml_models": dml_models,
        "balance_df": balance_df,
        "eval_df": eval_df,
        "t_learner_quintiles": t_quintiles,
        "X_test": X_te,
        "t_test": t_te,
        "y_test": y_te,
        "scores_test": scores,
        "cf_intervals": cf_intervals,
        "true_obs_ate": true_obs_ate,
        "obs_ref_summary": obs_ref,
    }


bundle = load_or_build_bundle()

st.title("🎯 CausalLift: Causal Inference & Uplift ROI Optimization Engine")
st.caption(
    "Beyond prediction P(Y|X): optimizing campaign targeting with Potential Outcomes, "
    "Double Machine Learning (Frisch-Waugh-Lovell), Honest Causal Forests, and DoWhy refutations."
)

with st.sidebar:
    st.header("💼 Campaign Unit Economics")
    margin = st.slider("Gross Margin (%)", min_value=10, max_value=80, value=40, step=5) / 100.0
    contact_cost = st.slider("Contact / Promo Cost ($)", min_value=0.05, max_value=2.00, value=0.35, step=0.05)
    cap_enabled = st.checkbox("Apply Max Campaign Budget Cap", value=True)
    max_budget = (
        st.slider("Max Budget ($)", min_value=200.0, max_value=4500.0, value=1200.0, step=100.0)
        if cap_enabled
        else None
    )
    break_even_tau = contact_cost / margin
    st.info(f"**Break-even incremental spend:** `${break_even_tau:.2f}` / customer")

econ = CampaignEconomics(margin=margin, contact_cost=contact_cost, max_budget=max_budget)
policy_df = benchmark_targeting_policies(
    bundle["y_test"], bundle["t_test"], bundle["scores_test"], econ
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "💰 ROI & Budget Simulator",
        "📈 Uplift & Qini Diagnostics",
        "🔬 Observational DML & DoWhy",
        "🧑‍💻 Customer CATE Scorer",
    ]
)

with tab1:
    st.subheader("Counterfactual Policy Profit Comparison (Held-Out RCT, n = 12,784)")
    best_row = policy_df.iloc[0]
    blanket_row = policy_df[policy_df["policy"].str.startswith("Blanket")].iloc[0]
    naive_row = policy_df[policy_df["policy"].str.startswith("Naive")].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Best Causal Policy Net Profit",
        f"${best_row['realized_net_profit']:,.2f}",
        delta=f"+${best_row['realized_net_profit'] - naive_row['realized_net_profit']:,.2f} vs Naive ML",
    )
    c2.metric("Best Policy ROI", f"{best_row['roi_pct']:.1f}%", delta=f"{best_row['target_rate_pct']}% targeted")
    c3.metric("Naive Predictive Profit", f"${naive_row['realized_net_profit']:,.2f}", delta=f"{naive_row['roi_pct']:.1f}% ROI")
    c4.metric("Blanket 100% Campaign", f"${blanket_row['realized_net_profit']:,.2f}", delta=f"Cost ${blanket_row['total_cost']:,.0f}")

    st.dataframe(policy_df, use_container_width=True, hide_index=True)

    st.markdown("### Profit Curve Across Budget Caps")
    budgets = np.linspace(300.0, 4500.0, 15)
    curve_rows = []
    for b in budgets:
        e_b = CampaignEconomics(margin=margin, contact_cost=contact_cost, max_budget=float(b))
        df_b = benchmark_targeting_policies(bundle["y_test"], bundle["t_test"], bundle["scores_test"], e_b)
        t_net = float(df_b[df_b["policy"].str.startswith("T-Learner")]["realized_net_profit"].iloc[0])
        n_net = float(df_b[df_b["policy"].str.startswith("Naive")]["realized_net_profit"].iloc[0])
        curve_rows.append({"Budget ($)": round(float(b), 0), "T-Learner Causal": t_net, "Naive Predictive": n_net})
    st.line_chart(pd.DataFrame(curve_rows).set_index("Budget ($)"))

with tab2:
    st.subheader("Generalized Qini & Balance Diagnostics")
    qini_img = ROOT / "assets" / "qini_curves.png"
    if qini_img.exists():
        st.image(str(qini_img), caption="Generalized Qini Curves on Held-Out RCT Spend ($)", use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Model Ranking Leaderboard**")
        st.dataframe(bundle["eval_df"], use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**T-Learner Quintiles (Persuadables vs Sleeping Dogs)**")
        st.dataframe(bundle["t_learner_quintiles"], use_container_width=True, hide_index=True)
    with st.expander("RCT Covariate Balance Check (All |SMD| < 0.10)"):
        st.dataframe(bundle["balance_df"], use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Observational Confounding Recovery (Double ML + DoWhy Refutation)")
    ref_summary = bundle["obs_ref_summary"]
    true_ate = bundle["true_obs_ate"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True Causal ATE", f"${true_ate:.2f}")
    m2.metric("Naive Biased Difference", f"${ref_summary['naive_biased_ate']:.2f}", delta="Severe Selection Bias", delta_color="inverse")
    m3.metric("DoWhy + LinearDML ATE", f"${ref_summary['dml_ate']:.2f}", delta=f"Error ${abs(ref_summary['dml_ate'] - true_ate):.2f}")
    m4.metric("Placebo Treatment Refuter", f"${ref_summary['refute_placebo_treatment']:.2f}", delta="Collapses near $0")

    dml_img = ROOT / "assets" / "observational_dml_refutation.png"
    if dml_img.exists():
        st.image(str(dml_img), use_container_width=True)

    cf_int = bundle["cf_intervals"]
    st.info(
        f"On the noisy zero-inflated Hillstrom RCT test set (`n={len(cf_int):,}`), Honest `CausalForestDML` "
        f"identified **{int(cf_int['is_significant_positive'].sum())}** customers with strictly positive 95% confidence bounds."
    )

with tab4:
    st.subheader("Score an Individual Customer Profile (CATE & Targeting Decision)")
    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.slider("Recency (months since last order)", 1, 12, 3)
        history = st.number_input("Historical Spend ($)", min_value=30.0, max_value=3500.0, value=220.0, step=20.0)
    with col2:
        mens = st.selectbox("Bought Men's Merchandise Before?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        womens = st.selectbox("Bought Women's Merchandise Before?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        newbie = st.selectbox("New Customer (<12 mos)?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    with col3:
        zip_code = st.selectbox("Location Type", ["Urban", "Surburban", "Rural"])
        channel = st.selectbox("Purchase Channel", ["Web", "Phone", "Multichannel"])

    row_dict = {col: 0.0 for col in bundle["feature_columns"]}
    row_dict.update(
        {
            "recency": float(recency),
            "history": float(history),
            "mens": float(mens),
            "womens": float(womens),
            "newbie": float(newbie),
            f"zip_code_{zip_code}": 1.0,
            f"channel_{channel}": 1.0,
        }
    )
    customer_df = pd.DataFrame([row_dict])[bundle["feature_columns"]]

    t_tau = float(bundle["meta_models"].t_learner.effect(customer_df.to_numpy())[0])
    x_tau = float(bundle["meta_models"].x_learner.effect(customer_df.to_numpy())[0])
    cf_tau = float(bundle["dml_models"].causal_forest.effect(customer_df.to_numpy())[0])
    lb, ub = bundle["dml_models"].causal_forest.effect_interval(customer_df.to_numpy(), alpha=0.05)

    expected_profit = margin * t_tau - contact_cost
    segment_label = (
        "Persuadable (Target!)"
        if expected_profit > 0
        else ("Sleeping Dog (Do Not Disturb!)" if t_tau < 0 else "Sure Thing / Lost Cause (Skip)")
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("T-Learner CATE (τ̂)", f"${t_tau:+.2f}")
    k2.metric("X-Learner CATE (τ̂)", f"${x_tau:+.2f}")
    k3.metric("CausalForest 95% CI", f"[${float(lb[0]):+.2f}, ${float(ub[0]):+.2f}]")
    k4.metric("Expected Net Profit", f"${expected_profit:+.2f}", delta=segment_label)
