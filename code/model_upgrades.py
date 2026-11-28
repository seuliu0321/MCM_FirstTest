"""
Model Upgrades for PODIUM Framework (2025 MCM Problem C):
1. Exact TreeSHAP attribution on GBRT (global + 2028 USA/CHN/GBR/FRA cases, verified < 1e-6).
2. Extended Benchmarks on 2012-2024 Expanding-Window OOF CV:
   - Two-Stage Hurdle Model (Logistic gate + Positive Ridge)
   - Endogenous Fractional-Share Conservation Model
   - Closed-Loop Coach Feedback (lagged Problem 2 breakpoints -> Problem 1 forecasting)
3. Five-Group Feature Ablation Study on 2012-2024 OOF CV.
4. Problem 2 Econometric Strengthening:
   - Dynamic Event-Study Parallel Trends (tau in [-3, +2], ref tau = -1)
   - Stabilized IPW Propensity-Balanced Staggered DID + SMD Covariate Balance
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

from utils import DATA_PROC_DIR, RESULTS_DIR, SEED, ensure_dirs, update_all_results
from problem1_medals import (
    FEATURE_COLS,
    build_feature_table,
    compute_metrics,
    fit_base_models,
    optimize_ensemble_weights,
)
from problem1_events import two_way_demean


FEATURE_LABELS = {
    "gold_ema": "Gold EMA (4-Games)",
    "total_ema": "Total EMA (4-Games)",
    "gold_lag1": "Prior Gold (t-4)",
    "total_lag1": "Prior Total (t-4)",
    "gold_mom": "Gold Momentum",
    "total_mom": "Total Momentum",
    "gold_std3": "Gold Volatility (3-Games)",
    "total_std3": "Total Volatility (3-Games)",
    "log_athletes_lag1": "Log Athletes (t-4)",
    "log_entries_lag1": "Log Entries (t-4)",
    "sports_count_lag1": "Sport Breadth (t-4)",
    "conv_rate_lag1": "Medal Conversion Rate (t-4)",
    "female_share_lag1": "Female Athlete Share (t-4)",
    "medal_history_ratio": "Historical Medal Frequency",
    "host_pre": "Pre-Host Flag (t+4)",
    "host_curr": "Current Host Flag (t)",
    "host_post": "Post-Host Flag (t-4)",
    "event_exposure": "Programme Event Exposure",
}


# ---------------------------------------------------------------------------
# 1. Exact TreeSHAP (Lundberg et al., 2020) for sklearn DecisionTreeRegressor
# ---------------------------------------------------------------------------
def _extend_path(m, p_z, p_o, p_i, d):
    m_ext = list(m) + [(d, p_z, p_o, 0.0 if len(m) == 0 else 0.0)]
    # Work directly on arrays of (feature, zero_frac, one_frac, weight)
    l = len(m)
    m_new = [[item[0], item[1], item[2], item[3]] for item in m]
    m_new.append([d, p_z, p_o, 1.0 if l == 0 else 0.0])
    for i in range(l - 1, -1, -1):
        m_new[i + 1][3] += p_o * m_new[i][3] * (i + 1) / (l + 1)
        m_new[i][3] = p_z * m_new[i][3] * (l - i) / (l + 1)
    return m_new


def _unwind_path(m, i):
    l = len(m) - 1
    n = m[l][3]
    m_out = [[item[0], item[1], item[2], item[3]] for item in m[:l]]
    p_o = m[i][2]
    p_z = m[i][1]
    if p_o != 0.0:
        for j in range(l - 1, -1, -1):
            t = m_out[j][3]
            m_out[j][3] = n * (l + 1) / ((j + 1) * p_o)
            n = t - m_out[j][3] * p_z * (l - j) / (l + 1)
    else:
        for j in range(l - 1, -1, -1):
            m_out[j][3] = (m_out[j][3] * (l + 1)) / (p_z * (l - j))
    for j in range(i, l):
        m_out[j][0] = m_out[j + 1 if j + 1 < l else j][0]
    # Reconstruct cleanly without index i
    res = []
    for j in range(l):
        src_idx = j if j < i else j + 1
        res.append([m[src_idx][0], m[src_idx][1], m[src_idx][2], m_out[j][3]])
    return res


def _unwound_sum(m, i):
    total = 0.0
    l = len(m) - 1
    p_o = m[i][2]
    p_z = m[i][1]
    n = m[l][3]
    if p_o != 0.0:
        for j in range(l - 1, -1, -1):
            tmp = n * (l + 1) / ((j + 1) * p_o)
            total += tmp
            n = m[j][3] - tmp * p_z * (l - j) / (l + 1)
    else:
        for j in range(l - 1, -1, -1):
            total += (m[j][3] * (l + 1)) / (p_z * (l - j))
    return total


def _tree_shap_single(tree, x, phi):
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    value = tree.value[:, 0, 0]
    node_weight = tree.weighted_n_node_samples

    def recurse(j, m, p_z, p_o, p_i):
        m = _extend_path(m, p_z, p_o, p_i, j if False else p_i)
        # Note: p_i carries feature index of incoming edge
        if children_left[j] == -1:  # Leaf
            for i in range(1, len(m)):
                w = _unwound_sum(m, i)
                phi[m[i][0]] += w * (m[i][2] - m[i][1]) * value[j]
        else:
            d = feature[j]
            a = children_left[j]
            b = children_right[j]
            hot, cold = (a, b) if x[d] <= threshold[j] else (b, a)
            r_hot = node_weight[hot] / node_weight[j]
            r_cold = node_weight[cold] / node_weight[j]

            inc_z = 1.0
            inc_o = 1.0
            k_idx = next((idx for idx, item in enumerate(m) if item[0] == d), -1)
            if k_idx >= 0:
                inc_z = m[k_idx][1]
                inc_o = m[k_idx][2]
                m = _unwind_path(m, k_idx)

            recurse(hot, m, inc_z * r_hot, inc_o, d)
            recurse(cold, m, inc_z * r_cold, 0.0, d)

    recurse(0, [], 1.0, 1.0, -1)


def compute_exact_gbrt_shap(gbr: GradientBoostingRegressor, X: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute exact Lundberg TreeSHAP values for a scikit-learn GBRT regressor."""
    n_samples, n_features = X.shape
    shap_vals = np.zeros((n_samples, n_features), dtype=float)
    lr = float(gbr.learning_rate)
    base_val = float(gbr.init_.predict(X[:1]).ravel()[0])

    # Expected value of each tree under weighted node samples = root value
    tree_baselines = 0.0
    for est_arr in gbr.estimators_:
        t = est_arr[0].tree_
        # Weighted average across leaves equals t.value[0, 0, 0]
        tree_baselines += float(t.value[0, 0, 0])
    phi_0 = base_val + lr * tree_baselines

    for s_idx in range(n_samples):
        x = X[s_idx]
        phi_row = np.zeros(n_features, dtype=float)
        for est_arr in gbr.estimators_:
            _tree_shap_single(est_arr[0].tree_, x, phi_row)
        shap_vals[s_idx] = lr * phi_row

    # Mandatory exactness verification
    preds = gbr.predict(X)
    max_err = float(np.max(np.abs(phi_0 + shap_vals.sum(axis=1) - preds)))
    assert max_err < 1e-6, f"TreeSHAP efficiency failed: max_err={max_err}"
    print(f"[TreeSHAP Verified] max(|phi_0 + sum(phi) - f(x)|) = {max_err:.2e}")
    return phi_0, shap_vals


def run_shap_analysis(ft: pd.DataFrame) -> dict:
    train_df = ft[ft["Year"] <= 2024].copy().reset_index(drop=True)
    test_2028 = ft[ft["Year"] == 2028].copy().reset_index(drop=True)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[FEATURE_COLS].values)
    y_tr = train_df["Total"].values
    X_28 = scaler.transform(test_2028[FEATURE_COLS].values)

    gbr = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        min_samples_leaf=5,
        random_state=SEED,
    )
    gbr.fit(X_tr, y_tr)

    phi_0, shap_tr = compute_exact_gbrt_shap(gbr, X_tr)
    _, shap_28 = compute_exact_gbrt_shap(gbr, X_28)

    # Save global SHAP long format + summary
    mean_abs = np.mean(np.abs(shap_tr), axis=0)
    global_rows = []
    for j, col in enumerate(FEATURE_COLS):
        global_rows.append({
            "Feature": col,
            "Label": FEATURE_LABELS[col],
            "Mean_Abs_SHAP": round(float(mean_abs[j]), 4),
        })
    global_summary = pd.DataFrame(global_rows).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    global_summary.to_csv(RESULTS_DIR / "p1_shap_global_summary.csv", index=False)

    # Save full matrix (training sample SHAP + scaled feature values for Beeswarm)
    shap_mat_df = pd.DataFrame(shap_tr, columns=[f"shap_{c}" for c in FEATURE_COLS])
    feat_std_df = pd.DataFrame(X_tr, columns=[f"z_{c}" for c in FEATURE_COLS])
    full_shap = pd.concat([train_df[["NOC", "Year", "Total"]], shap_mat_df, feat_std_df], axis=1)
    full_shap.to_csv(RESULTS_DIR / "p1_shap_global.csv", index=False)

    # Save 2028 individual decompositions for USA, CHN, GBR, FRA
    case_nocs = ["USA", "CHN", "GBR", "FRA"]
    case_rows = []
    for noc in case_nocs:
        idx = test_2028.index[test_2028["NOC"] == noc][0]
        pred_val = float(gbr.predict(X_28[idx:idx + 1])[0])
        for j, col in enumerate(FEATURE_COLS):
            case_rows.append({
                "NOC": noc,
                "Feature": col,
                "Label": FEATURE_LABELS[col],
                "SHAP_Value": round(float(shap_28[idx, j]), 4),
                "Raw_Feature_Value": round(float(test_2028.loc[idx, col]), 4),
                "Base_Value_Phi0": round(phi_0, 4),
                "GBRT_Pred_2028": round(pred_val, 4),
            })
    pd.DataFrame(case_rows).to_csv(RESULTS_DIR / "p1_shap_2028_cases.csv", index=False)

    return {
        "phi_0": round(phi_0, 4),
        "top5_global_shap": global_summary.head(5).to_dict("records"),
    }


# ---------------------------------------------------------------------------
# 2. Extended Benchmarks (Hurdle & Fractional-Share), Ablation & Closed-Loop
# ---------------------------------------------------------------------------
def evaluate_ensemble_cv(ft_df: pd.DataFrame, cols: list[str], target: str = "Total") -> dict:
    val_years = [2012, 2016, 2020, 2024]
    oof_preds, oof_true = [], []
    for vy in val_years:
        tr = ft_df[ft_df["Year"] < vy]
        va = ft_df[ft_df["Year"] == vy]
        X_tr, y_tr, X_te = tr[cols].values, tr[target].values, va[cols].values

        # Standardize & reuse same 3 base learners when cols == FEATURE_COLS or generic subset
        scaler_log = StandardScaler()
        n_log = sum(1 for c in cols if c in ("gold_ema", "total_ema", "gold_lag1", "total_lag1"))
        X_tr_l = X_tr.copy()
        X_te_l = X_te.copy()
        if n_log > 0:
            X_tr_l[:, :n_log] = np.log1p(np.maximum(0.0, X_tr_l[:, :n_log]))
            X_te_l[:, :n_log] = np.log1p(np.maximum(0.0, X_te_l[:, :n_log]))
        X_tr_ls = scaler_log.fit_transform(X_tr_l)
        X_te_ls = scaler_log.transform(X_te_l)

        scaler_lin = StandardScaler()
        X_tr_s = scaler_lin.fit_transform(X_tr)
        X_te_s = scaler_lin.transform(X_te)

        X_tr_sm = sm.add_constant(X_tr_ls, has_constant="add")
        X_te_sm = sm.add_constant(X_te_ls, has_constant="add")
        try:
            pois = sm.GLM(y_tr, X_tr_sm, family=sm.families.Poisson()).fit(maxiter=200)
            mu_p = np.clip(pois.fittedvalues, 1e-4, None)
            a_hat = float(np.clip(np.mean(((y_tr - mu_p) ** 2 - mu_p) / (mu_p ** 2)), 0.05, 1.5))
            nb = sm.GLM(y_tr, X_tr_sm, family=sm.families.NegativeBinomial(alpha=a_hat)).fit(maxiter=200)
            p1 = np.clip(nb.predict(X_te_sm), 0.0, 150.0)
            if np.isnan(p1).any():
                raise ValueError
        except Exception:
            r_fb = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(X_tr_ls, y_tr)
            p1 = np.clip(r_fb.predict(X_te_ls), 0.0, 150.0)

        p2 = np.clip(RidgeCV(alphas=np.logspace(0, 3, 25)).fit(X_tr_s, y_tr).predict(X_te_s), 0.0, 150.0)
        p3 = np.clip(
            GradientBoostingRegressor(
                loss="squared_error", n_estimators=120, max_depth=3,
                learning_rate=0.05, subsample=0.85, min_samples_leaf=5, random_state=SEED
            ).fit(X_tr_s, y_tr).predict(X_te_s),
            0.0, 150.0,
        )
        oof_preds.append(np.vstack([p1, p2, p3]).T)
        oof_true.append(va[target].values)

    P_oof = np.vstack(oof_preds)
    y_oof = np.concatenate(oof_true)
    w = optimize_ensemble_weights(P_oof, y_oof)
    m = compute_metrics(y_oof, P_oof @ w)
    return m


def run_benchmarks_ablation_feedback(ft: pd.DataFrame, panel_cy: pd.DataFrame) -> dict:
    val_years = [2012, 2016, 2020, 2024]

    # A. Hurdle & Fractional-Share Benchmark Models on 2012-2024 OOF CV
    hurdle_preds, share_preds, y_all = [], [], []
    for vy in val_years:
        tr = ft[ft["Year"] < vy].copy()
        va = ft[ft["Year"] == vy].copy()
        sc = StandardScaler()
        X_tr = sc.fit_transform(tr[FEATURE_COLS].values)
        X_te = sc.transform(va[FEATURE_COLS].values)
        y_tr = tr["Total"].values

        # 1. Two-Stage Hurdle: L2 Logistic gate * Positive Ridge
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
        clf.fit(X_tr, (y_tr > 0).astype(int))
        p_pos = clf.predict_proba(X_te)[:, 1]
        pos_mask = y_tr > 0
        reg_pos = RidgeCV(alphas=np.logspace(0, 3, 25)).fit(X_tr[pos_mask], y_tr[pos_mask])
        mu_pos = np.clip(reg_pos.predict(X_te), 0.0, 150.0)
        hurdle_preds.append(p_pos * mu_pos)

        # 2. Fractional-Share Conservation Model: predict share of total Games pool
        tr_tot_yr = tr.groupby("Year")["Total"].transform("sum").values
        share_tr = y_tr / np.maximum(tr_tot_yr, 1.0)
        reg_sh = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(X_tr, share_tr)
        raw_sh = np.clip(reg_sh.predict(X_te), 0.0, None)
        norm_sh = raw_sh / np.maximum(raw_sh.sum(), 1e-9)
        actual_pool_vy = float(va["Total"].sum())
        share_preds.append(norm_sh * actual_pool_vy)

        y_all.append(va["Total"].values)

    y_vec = np.concatenate(y_all)
    m_hurdle = compute_metrics(y_vec, np.concatenate(hurdle_preds))
    m_share = compute_metrics(y_vec, np.concatenate(share_preds))
    m_base = evaluate_ensemble_cv(ft, FEATURE_COLS, "Total")

    bench_df = pd.DataFrame([
        {"Model": "Two-Stage Hurdle (Logit x Pos-Ridge)", **m_hurdle},
        {"Model": "Fractional-Share Conservation", **m_share},
        {"Model": "PODIUM SLSQP Ensemble (Ours)", **m_base},
    ])
    bench_df.to_csv(RESULTS_DIR / "p1_benchmarks_extended.csv", index=False)

    # B. Closed-Loop Coach Feedback: lag Problem 2 breakpoints strictly prior to edition t
    bp = pd.read_csv(RESULTS_DIR / "p2_coach_breakpoints.csv")
    bp_map = {}
    for _, r in bp.iterrows():
        bp_map.setdefault(r["NOC"], []).append(int(r["t0"]))

    ft_cl = ft.copy()
    ft_cl["coach_shock_lag"] = ft_cl.apply(
        lambda r: sum(1 for t0 in bp_map.get(r["NOC"], []) if (r["Year"] - 8) <= t0 <= (r["Year"] - 4)),
        axis=1,
    )
    m_closed = evaluate_ensemble_cv(ft_cl, FEATURE_COLS + ["coach_shock_lag"], "Total")
    cl_df = pd.DataFrame([
        {"Setting": "Baseline PODIUM Ensemble", **m_base, "Delta_RMSE": 0.0},
        {"Setting": "+ Lagged Coach Breakpoint (Closed-Loop)", **m_closed, "Delta_RMSE": round(m_closed["RMSE"] - m_base["RMSE"], 4)},
    ])
    cl_df.to_csv(RESULTS_DIR / "p1_closed_loop_ablation.csv", index=False)

    # C. 5-Group Feature Ablation Study on 2012-2024 OOF CV
    ablation_groups = {
        "Drop Historical EMA & Lags": ["gold_ema", "total_ema", "gold_lag1", "total_lag1"],
        "Drop 3-Stage Host Flags": ["host_pre", "host_curr", "host_post"],
        "Drop Delegation & Breadth": ["log_athletes_lag1", "log_entries_lag1", "sports_count_lag1", "conv_rate_lag1", "female_share_lag1"],
        "Drop Programme Exposure": ["event_exposure"],
        "Drop Momentum & Volatility": ["gold_mom", "total_mom", "gold_std3", "total_std3", "medal_history_ratio"],
    }
    abl_rows = []
    for grp_name, drop_cols in ablation_groups.items():
        kept = [c for c in FEATURE_COLS if c not in drop_cols]
        m_abl = evaluate_ensemble_cv(ft, kept, "Total")
        abl_rows.append({
            "Ablation": grp_name,
            "OOF_RMSE": round(m_abl["RMSE"], 4),
            "Delta_RMSE": round(m_abl["RMSE"] - m_base["RMSE"], 4),
            "OOF_MAE": round(m_abl["MAE"], 4),
            "OOF_R2": round(m_abl["R2"], 4),
        })
    abl_df = pd.DataFrame(abl_rows).sort_values("Delta_RMSE", ascending=False).reset_index(drop=True)
    abl_df.to_csv(RESULTS_DIR / "p5_ablation_study.csv", index=False)

    return {
        "benchmarks": bench_df.to_dict("records"),
        "closed_loop": cl_df.to_dict("records"),
        "ablation": abl_df.to_dict("records"),
    }


# ---------------------------------------------------------------------------
# 3. Problem 2 Econometric Upgrades: Event-Study & IPW-Balanced DID
# ---------------------------------------------------------------------------
def run_p2_econometric_upgrades() -> dict:
    panel_csy = pd.read_csv(DATA_PROC_DIR / "panel_country_sport_year.csv")
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    bp = pd.read_csv(RESULTS_DIR / "p2_coach_breakpoints.csv")

    df = panel_csy[panel_csy["Year"] >= 1972].merge(
        panel_cy[["NOC", "Year", "Total", "is_special_noc"]].drop_duplicates(),
        on=["NOC", "Year"], how="left"
    )
    df = df[(df["is_special_noc"] == 0) & (df["events_in_prog"] > 0)].copy()
    df["T_other"] = np.maximum(0.0, df["Total"].fillna(0.0) - df["sport_medals"])
    df["log_events"] = np.log(df["events_in_prog"].clip(lower=1.0))
    df["log_ath"] = np.log1p(df["athletes"])
    df["log_T_other"] = np.log1p(df["T_other"])
    df["entity_id"] = df["NOC"] + "_" + df["Canonical_Sport"]

    # Map earliest breakpoint per entity for clean event-study relative time
    earliest_t0 = bp.groupby(["NOC", "Canonical_Sport"])["t0"].min().to_dict()
    event_map = {}
    for _, r in bp.iterrows():
        event_map.setdefault((r["NOC"], r["Canonical_Sport"]), []).append(int(r["t0"]))

    # A. Dynamic Event-Study Parallel Trends (binned far endpoints + tau = -3,-2, [ref -1], 0, +1, +2)
    tau_vals = [-3, -2, 0, 1, 2]
    tau_cols = ["tau_far_pre"] + [f"tau_{'m' + str(abs(tv)) if tv < 0 else 'p' + str(tv)}" for tv in tau_vals] + ["tau_far_post"]
    for cname in tau_cols:
        df[cname] = 0.0

    for idx, r in df.iterrows():
        t0 = earliest_t0.get((r["NOC"], r["Canonical_Sport"]))
        if t0 is not None:
            rel = (int(r["Year"]) - t0) // 4
            if rel <= -4:
                df.at[idx, "tau_far_pre"] = 1.0
            elif rel >= 3:
                df.at[idx, "tau_far_post"] = 1.0
            elif rel in tau_vals:
                cname = f"tau_{'m' + str(abs(rel)) if rel < 0 else 'p' + str(rel)}"
                df.at[idx, cname] = 1.0

    ctrl_cols = ["log_events", "host_curr", "log_ath", "log_T_other"]
    es_vars = ["sport_medals"] + tau_cols + ctrl_cols
    dm_es = two_way_demean(df, es_vars, "entity_id", "Year")
    es_mod = sm.OLS(dm_es["sport_medals"], dm_es[tau_cols + ctrl_cols]).fit(
        cov_type="cluster", cov_kwds={"groups": df["entity_id"]}
    )

    # Joint Wald test on pre-trends (tau_-3 = tau_-2 = 0; indices 1 and 2)
    R = np.zeros((2, len(tau_cols + ctrl_cols)))
    R[0, 1] = 1.0
    R[1, 2] = 1.0
    b_pre = R @ es_mod.params.values
    V_pre = R @ es_mod.cov_params().values @ R.T
    wald_stat = float(b_pre.T @ np.linalg.inv(V_pre) @ b_pre)
    pretrend_p = float(1.0 - chi2.cdf(wald_stat, df=2))

    es_rows = []
    tau_labels = {-3: "t0-12", -2: "t0-8", -1: "t0-4 (Ref)", 0: "t0 (Onset)", 1: "t0+4", 2: "t0+8"}
    for tv in [-3, -2, -1, 0, 1, 2]:
        if tv == -1:
            es_rows.append({"tau": -1, "label": tau_labels[-1], "coef": 0.0, "se": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_value": 1.0})
        else:
            cname = f"tau_{'m' + str(abs(tv)) if tv < 0 else 'p' + str(tv)}"
            c = float(es_mod.params[cname])
            se = float(es_mod.bse[cname])
            es_rows.append({
                "tau": tv,
                "label": tau_labels[tv],
                "coef": round(c, 4),
                "se": round(se, 4),
                "ci_lo": round(c - 1.96 * se, 4),
                "ci_hi": round(c + 1.96 * se, 4),
                "p_value": float(es_mod.pvalues[cname]),
            })
    es_df = pd.DataFrame(es_rows)
    es_df.to_csv(RESULTS_DIR / "p2_event_study.csv", index=False)

    # B. Stabilized IPW Propensity-Score Balanced Staggered DID
    df["D_coach"] = df.apply(
        lambda r: int(any(t0 <= r["Year"] <= t0 + 8 for t0 in event_map.get((r["NOC"], r["Canonical_Sport"]), []))),
        axis=1,
    )
    ent_covs = df.groupby("entity_id", as_index=False).agg(
        ever_treated=("D_coach", "max"),
        mean_log_events=("log_events", "mean"),
        mean_log_ath=("log_ath", "mean"),
        mean_log_T_other=("log_T_other", "mean"),
        pre_medal_mean=("sport_medals", lambda s: float(s.iloc[:min(3, len(s))].mean())),
    )
    cov_names = ["mean_log_events", "mean_log_ath", "mean_log_T_other", "pre_medal_mean"]
    X_ps = StandardScaler().fit_transform(ent_covs[cov_names].values)
    y_ps = ent_covs["ever_treated"].values
    ps_mod = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(X_ps, y_ps)
    ps = np.clip(ps_mod.predict_proba(X_ps)[:, 1], 0.05, 0.95)
    p_treat = float(y_ps.mean())
    ent_covs["ipw_w"] = np.where(y_ps == 1, p_treat / ps, (1.0 - p_treat) / (1.0 - ps))

    def smd_calc(col, w_arr):
        m1 = np.average(ent_covs.loc[y_ps == 1, col], weights=w_arr[y_ps == 1])
        m0 = np.average(ent_covs.loc[y_ps == 0, col], weights=w_arr[y_ps == 0])
        v1 = np.average((ent_covs.loc[y_ps == 1, col] - m1) ** 2, weights=w_arr[y_ps == 1])
        v0 = np.average((ent_covs.loc[y_ps == 0, col] - m0) ** 2, weights=w_arr[y_ps == 0])
        return abs(m1 - m0) / np.sqrt(0.5 * (v1 + v0) + 1e-9)

    bal_rows = []
    w_unw = np.ones(len(ent_covs))
    w_ipw = ent_covs["ipw_w"].values
    for c in cov_names:
        bal_rows.append({
            "Covariate": c,
            "SMD_Before": round(float(smd_calc(c, w_unw)), 4),
            "SMD_After_IPW": round(float(smd_calc(c, w_ipw)), 4),
        })
    bal_df = pd.DataFrame(bal_rows)
    bal_df.to_csv(RESULTS_DIR / "p2_ipw_balance.csv", index=False)

    df = df.merge(ent_covs[["entity_id", "ipw_w"]], on="entity_id", how="left")
    dm_ipw = two_way_demean(df, ["sport_medals", "sport_gold", "D_coach"] + ctrl_cols, "entity_id", "Year")
    ipw_tot = sm.WLS(dm_ipw["sport_medals"], dm_ipw[["D_coach"] + ctrl_cols], weights=df["ipw_w"]).fit(
        cov_type="cluster", cov_kwds={"groups": df["entity_id"]}
    )
    ipw_gld = sm.WLS(dm_ipw["sport_gold"], dm_ipw[["D_coach"] + ctrl_cols], weights=df["ipw_w"]).fit(
        cov_type="cluster", cov_kwds={"groups": df["entity_id"]}
    )

    ipw_df = pd.DataFrame([
        {
            "Outcome": "Total_Sport_Medals",
            "IPW_DID_ATT": round(float(ipw_tot.params["D_coach"]), 4),
            "Std_Err": round(float(ipw_tot.bse["D_coach"]), 4),
            "CI95_lo": round(float(ipw_tot.conf_int().loc["D_coach", 0]), 4),
            "CI95_hi": round(float(ipw_tot.conf_int().loc["D_coach", 1]), 4),
            "p_value": float(ipw_tot.pvalues["D_coach"]),
        },
        {
            "Outcome": "Gold_Sport_Medals",
            "IPW_DID_ATT": round(float(ipw_gld.params["D_coach"]), 4),
            "Std_Err": round(float(ipw_gld.bse["D_coach"]), 4),
            "CI95_lo": round(float(ipw_gld.conf_int().loc["D_coach", 0]), 4),
            "CI95_hi": round(float(ipw_gld.conf_int().loc["D_coach", 1]), 4),
            "p_value": float(ipw_gld.pvalues["D_coach"]),
        },
    ])
    ipw_df.to_csv(RESULTS_DIR / "p2_ipw_did.csv", index=False)

    return {
        "event_study_pretrend_wald": round(wald_stat, 4),
        "event_study_pretrend_p": round(pretrend_p, 4),
        "event_study_coefs": es_rows,
        "ipw_balance_max_smd_before": round(float(bal_df["SMD_Before"].max()), 4),
        "ipw_balance_max_smd_after": round(float(bal_df["SMD_After_IPW"].max()), 4),
        "ipw_did_estimates": ipw_df.to_dict("records"),
    }


def main() -> None:
    ensure_dirs()
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    panel_csy = pd.read_csv(DATA_PROC_DIR / "panel_country_sport_year.csv")
    clean_prog = pd.read_csv(DATA_PROC_DIR / "clean_programs.csv")
    ft = build_feature_table(panel_cy, panel_csy, clean_prog, gamma=0.65, start_year=1988, include_2028=True)

    shap_res = run_shap_analysis(ft)
    bench_res = run_benchmarks_ablation_feedback(ft, panel_cy)
    econ_res = run_p2_econometric_upgrades()

    payload = {
        "shap": shap_res,
        **bench_res,
        "econometrics": econ_res,
    }
    update_all_results("model_upgrades", payload)
    print("\n=== MODEL UPGRADES SUMMARY ===")
    print("Extended Benchmarks:\n", pd.read_csv(RESULTS_DIR / "p1_benchmarks_extended.csv").to_string(index=False))
    print("\nClosed-Loop Coach Feedback:\n", pd.read_csv(RESULTS_DIR / "p1_closed_loop_ablation.csv").to_string(index=False))
    print("\nFeature Ablation:\n", pd.read_csv(RESULTS_DIR / "p5_ablation_study.csv").to_string(index=False))
    print(f"\nEvent-Study Pre-trend p = {econ_res['event_study_pretrend_p']:.4f}")
    print("Event-Study Coefs:\n", pd.read_csv(RESULTS_DIR / "p2_event_study.csv").to_string(index=False))
    print("IPW Balance:\n", pd.read_csv(RESULTS_DIR / "p2_ipw_balance.csv").to_string(index=False))
    print("IPW-DID:\n", pd.read_csv(RESULTS_DIR / "p2_ipw_did.csv").to_string(index=False))


if __name__ == "__main__":
    main()
