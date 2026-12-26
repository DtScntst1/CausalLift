# 🎯 CausalLift — Causal Inference & Uplift ROI Optimization Engine

> **Moving beyond predictive ML (`P(Y|X)`) to causal decision intelligence (`τ(X) = E[Y(1) - Y(0) | X]`): identifying *Persuadables*, avoiding *Sleeping Dogs*, and maximizing net profit under budget constraints.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Econometrics & Causal ML](https://img.shields.io/badge/Causal_ML-DoWhy_%7C_EconML-0F766E.svg)](https://www.pywhy.org/)
[![Tests](https://img.shields.io/badge/pytest-13%20passed-22C55E.svg)](tests/)
[![Tracking](https://img.shields.io/badge/MLflow-SQLite_Tracked-2563EB.svg)](src/causallift/tracking.py)

---

## 💡 Why Predictive ML Wastes Marketing Budget

Standard campaign models rank customers by baseline outcome probability or expected spend ($\mathbb{E}[Y \mid X]$). That targets **Sure Things**—high-value customers who would buy *even without a campaign*—and ignores negative-response **Sleeping Dogs**.

**CausalLift** estimates the **Conditional Average Treatment Effect (CATE)** and pairs it with **unit-economics optimization** ($\hat{\pi}_i = m \cdot \hat{\tau}_{\text{spend}}(x_i) - c$) to answer:
1. **Who changes behavior *because* of the treatment?** (*Persuadables* vs. *Sure Things* / *Lost Causes* / *Sleeping Dogs*)
2. **Does our causal estimate survive observational selection bias?** (*Double Machine Learning + Frisch–Waugh–Lovell orthogonalization + DoWhy refutations*)
3. **Which customers maximize net profit under a fixed campaign budget $B$?**

---

## 🏗️ Architecture & Causal Workflow

```mermaid
flowchart LR
    A["64k Hillstrom RCT Dataset<br/>(42,613 Mens vs No E-Mail)"] --> B["Pandera Schema & Leakage Guard<br/>(Pre-Treatment X only)"]
    B --> C["Covariate Balance Audit<br/>(All |SMD| <= 0.0137 < 0.10)"]
    C --> D["Meta-Learners & DML<br/>(S/T/X-Learner, LinearDML, CausalForestDML)"]
    D --> E["Generalized Qini &<br/>Decile Calibration"]
    C --> F["Observational Bias Stress Test<br/>(DoWhy + FWL Orthogonalization + Refuters)"]
    E --> G["Budget-Constrained ROI Optimizer<br/>(margin * tau_spend - cost > 0)"]
    G --> H["MLflow SQLite + Streamlit Simulator"]
```

---

## 📊 Verified Results on Real Hillstrom RCT Data (`n_test = 12,784`)

### 1. Counterfactual Profit Under Fixed `$1,200` Budget Cap (`Margin = 40%`, `Cost = $0.35`)

With the **exact same `$1,200` campaign budget** (`3,428` targeted users = `26.81%`), CausalLift (`T-Learner`) generates **5.9× higher realized net profit** than a standard predictive baseline (`$1,025.82` vs. `$174.00`)—and beats a `$4,474` blanket campaign while spending **73% less budget**:

| Targeting Policy | Targeted Users | Campaign Cost | Empirical Uplift / User | Realized Net Profit | ROI (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **T-Learner (LightGBM) (ROI-Optimal)** | **3,428 (26.8%)** | **\$1,199.80** | **+\$1.6231** | **+\$1,025.82** | **85.5%** |
| Blanket Campaign (Target All 100%) | 12,784 (100%) | \$4,474.40 | +\$1.0265 | +\$774.62 | 17.3% |
| CausalForestDML (Honest) (ROI-Optimal) | 3,428 (26.8%) | \$1,199.80 | +\$1.2779 | +\$552.50 | 46.0% |
| X-Learner (LightGBM) (ROI-Optimal) | 3,428 (26.8%) | \$1,199.80 | +\$1.2326 | +\$490.35 | 40.9% |
| Naive Predictive `E[Y\|X]` (Top 3,428) | 3,428 (26.8%) | \$1,199.80 | +\$1.0019 | +\$174.00 | 14.5% |

*(Unconstrained optimization targeting break-even $\hat{\tau}_{\text{spend}} > \$0.875$ selects `4,251` users (`33.25%`) and delivers **+\$1,485.78 net profit (99.9% ROI)** vs. **+\$774.62 (17.3% ROI)** for targeting everyone.)*

![ROI Policy Comparison](assets/roi_policy_comparison.png)

---

### 2. Generalized Qini Curves (Continuous Spend `$`)

Because `scikit-uplift`'s built-in `qini_auc_score` only supports binary `0/1` targets, CausalLift implements a **generalized Radcliffe (2007) Qini curve** validated with exact numerical parity against `sklift` on binary outcomes and applied cleanly to zero-inflated continuous spending (`$`).

![Generalized Qini Curves](assets/qini_curves.png)

| Model | `qini_auc` | `uplift@20%` (\$) | `uplift@40%` (\$) |
| :--- | :---: | :---: | :---: |
| **T-Learner (LightGBM)** | **0.1543** | **+\$1.7309** | +\$1.5166 |
| X-Learner (LightGBM) | 0.1308 | +\$1.4673 | **+\$1.6249** |
| Naive Predictive `E[Y\|X]` | 0.0944 | +\$1.6117 | +\$1.2566 |
| S-Learner (LightGBM) | 0.0912 | +\$0.4412 | +\$1.3829 |
| CausalForestDML (Honest) | 0.0352 | +\$1.5053 | +\$0.9391 |
| LinearDML (Full-Rank FWL) | 0.0074 | +\$0.3521 | +\$0.7878 |

---

### 3. Observational Confounding Recovery & `DoWhy` Refutation Suite

In real enterprises, treatment assignment is rarely randomized—high-spending recent buyers disproportionately receive promotions (**selection bias**). On `8,000` real Hillstrom covariate rows with injected VIP selection bias (enforcing Positivity $0.08 \le e(X) \le 0.92$):

* **True Causal ATE:** **`$3.1036`**
* **Naive Biased Difference ($\bar{Y}_1 - \bar{Y}_0$):** **`$14.5483`** *(+369% upward bias)*
* **`DoWhy + EconML LinearDML` ATE:** **`$3.2014`** *(recovers the causal effect via cross-fitted Frisch–Waugh–Lovell orthogonalization)*
* **`DoWhy` Refutations:** Random Common Cause **`$3.2058`** · Data Subset (80%) **`$3.2086`** · Placebo Permutation **`$0.0318`**

![Observational DML & DoWhy Refutations](assets/observational_dml_refutation.png)

---

## 🛠️ Engineering Highlights

* **Data Contracts & Leakage Guards ([data.py](src/causallift/data.py)):** `Pandera` schema validation plus automated assertions ensuring post-treatment variables (`visit`, `conversion`, `spend`, `segment`) never leak into pre-treatment covariates `X`.
* **Covariate Balance Audit:** Industry-standard Standardized Mean Difference (`|SMD| < 0.10`) check across all 11 encoded features (max `|SMD| = 0.0137` on Hillstrom RCT).
* **Full-Rank OLS Guard ([causal_dml.py](src/causallift/causal_dml.py)):** Automatically drops one reference level per one-hot group before `LinearDML` Stage-2 estimation to avoid the dummy-variable trap.
* **SQLite MLflow 3.x Tracking ([tracking.py](src/causallift/tracking.py)):** Logs experiment parameters, Qini AUCs, target rates, and realized net profits to `mlruns/mlflow.db`.
* **13 Automated `pytest` & CI Tests ([tests/](tests/), [.github/workflows/ci.yml](.github/workflows/ci.yml)):** Covers schema rejection, leakage prevention, SMD edge cases, Qini binary parity, heterogeneous uplift recovery, DML refutations, budget knapsack rules, chart generation, and headless Streamlit `AppTest` rendering.

---

## 🚀 Quickstart

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\activate      # Windows (or source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# 2. Run all 13 unit, causal, and UI smoke tests
pytest

# 3. Execute the full pipeline (downloads 443KB Hillstrom RCT, fits models, exports charts & MLflow runs)
python run_pipeline.py

# 4. Launch the interactive Streamlit Policy Simulator
streamlit run app.py
```

---

## 👤 Author

**Mahsun Yalcin, Ph.D.** — *Data Scientist & Economist*  
Connecting econometric causal identification with production Machine Learning.  
[LinkedIn](https://www.linkedin.com/in/mahsun-yalcin/) · [GitHub](https://github.com/DtScntst1)
