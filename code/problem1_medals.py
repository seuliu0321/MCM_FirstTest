import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV, PoissonRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from utils import (
    DATA_PROC_DIR,
    RESULTS_DIR,
    PALETTE,
    SEED,
    apply_mcm_style,
    ensure_dirs,
    save_fig,
    update_all_results,
)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import mark_inset


FEATURE_COLS = [
    "gold_ema",
    "total_ema",
    "gold_lag1",
    "total_lag1",
    "gold_mom",
    "total_mom",
    "gold_std3",
    "total_std3",
    "log_athletes_lag1",
    "log_entries_lag1",
    "sports_count_lag1",
    "conv_rate_lag1",
    "female_share_lag1",
    "medal_history_ratio",
    "host_pre",
    "host_curr",
    "host_post",
    "event_exposure",
]


def build_feature_table(
    panel_cy: pd.DataFrame,
    panel_csy: pd.DataFrame,
    clean_prog: pd.DataFrame,
    gamma: float = 0.65,
    start_year: int = 1988,
    include_2028: bool = True,
) -> pd.DataFrame:
    """Build strictly leak-free lagged features for each (NOC, Year)."""
    df = panel_cy.copy()
    # Exclude non-sovereign special teams from sovereign country modeling
    df = df[df["is_special_noc"] == 0].copy()

    all_years = sorted(df["Year"].unique())
    if include_2028:
        active_2024 = df[df["Year"] == 2024][["NOC"]].copy()
        active_2024["Year"] = 2028
        active_2024["Gold"] = 0
        active_2024["Silver"] = 0
        active_2024["Bronze"] = 0
        active_2024["Total"] = 0
        active_2024["host_curr"] = (active_2024["NOC"] == "USA").astype(int)
        active_2024["host_pre"] = (active_2024["NOC"] == "AUS").astype(int)
        active_2024["host_post"] = (active_2024["NOC"] == "FRA").astype(int)
        active_2024["boycott"] = 0
        active_2024["is_special_noc"] = 0
        active_2024["total_events_official"] = 329.0
        for col in ["athletes", "entries", "sports_count", "female_entries", "indiv_entries", "female_share", "indiv_share", "first_medal_year", "was_zero_before_t", "won_first_medal_at_t"]:
            active_2024[col] = np.nan
        df = pd.concat([df, active_2024], ignore_index=True)

    # Precompute sport medal shares up to t-4 and program events at t
    prog_map = clean_prog.set_index(["Canonical_Sport", "Year"])["events_in_prog"].to_dict()
    prog_2024 = clean_prog[clean_prog["Year"] == 2024].set_index("Canonical_Sport")["events_in_prog"].to_dict()

    # Build lookup dictionaries indexed by (NOC, Year)
    df = df.sort_values(["NOC", "Year"]).reset_index(drop=True)
    rec = {}
    for _, r in df.iterrows():
        rec[(r["NOC"], int(r["Year"]))] = r

    # Precompute sport medals lookup (NOC, Year) -> dict(sport -> medals)
    csy_grouped = {}
    for (noc, yr), grp in panel_csy.groupby(["NOC", "Year"]):
        csy_grouped[(noc, int(yr))] = dict(zip(grp["Canonical_Sport"], grp["sport_medals"]))

    rows = []
    target_years = [y for y in sorted(df["Year"].unique()) if y >= start_year]

    for _, r in df[df["Year"].isin(target_years)].iterrows():
        noc = r["NOC"]
        yr = int(r["Year"])

        # Collect past years strictly < yr (up to 4 prior Games = 16 years)
        past_years = [yr - 4 * k for k in range(1, 5)]
        prev1 = rec.get((noc, yr - 4))
        prev2 = rec.get((noc, yr - 8))

        def ema_val(col: str) -> float:
            num, den = 0.0, 0.0
            for k, py in enumerate(past_years, start=1):
                pr = rec.get((noc, py))
                if pr is not None and pd.notna(pr[col]):
                    w = gamma ** (k - 1)
                    num += w * float(pr[col])
                    den += w
            return num / den if den > 0 else 0.0

        gold_ema = ema_val("Gold")
        total_ema = ema_val("Total")
        gold_lag1 = float(prev1["Gold"]) if prev1 is not None else 0.0
        total_lag1 = float(prev1["Total"]) if prev1 is not None else 0.0
        gold_lag2 = float(prev2["Gold"]) if prev2 is not None else gold_lag1
        total_lag2 = float(prev2["Total"]) if prev2 is not None else total_lag1

        g_hist = [float(rec[(noc, py)]["Gold"]) for py in past_years[:3] if (noc, py) in rec]
        t_hist = [float(rec[(noc, py)]["Total"]) for py in past_years[:3] if (noc, py) in rec]

        # Historical medal participation ratio strictly before yr
        prior_all = [rec[(noc, y)] for y in all_years if y < yr and (noc, y) in rec]
        if prior_all:
            med_ratio = sum(1 for pr in prior_all if pr["Total"] > 0) / len(prior_all)
        else:
            med_ratio = 0.0

        ath_lag1 = float(prev1["athletes"]) if (prev1 is not None and pd.notna(prev1["athletes"])) else 0.0
        ent_lag1 = float(prev1["entries"]) if (prev1 is not None and pd.notna(prev1["entries"])) else 0.0
        sp_lag1 = float(prev1["sports_count"]) if (prev1 is not None and pd.notna(prev1["sports_count"])) else 0.0
        fem_lag1 = float(prev1["female_share"]) if (prev1 is not None and pd.notna(prev1["female_share"])) else 0.0

        # Event exposure M_{c,t}^{exp}: weighted program events at year t using past 3 Games medal share
        sport_med_sum = {}
        for py in past_years[:3]:
            for sp, val in csy_grouped.get((noc, py), {}).items():
                sport_med_sum[sp] = sport_med_sum.get(sp, 0.0) + float(val)
        tot_sp_med = sum(sport_med_sum.values())
        if tot_sp_med > 0:
            exp_val = 0.0
            for sp, mval in sport_med_sum.items():
                ev_t = prog_2024.get(sp, 0.0) if yr == 2028 else prog_map.get((sp, yr), 0.0)
                exp_val += (mval / tot_sp_med) * ev_t
        else:
            exp_val = 0.0

        rows.append({
            "NOC": noc,
            "Year": yr,
            "Gold": int(r["Gold"]),
            "Total": int(r["Total"]),
            "gold_ema": gold_ema,
            "total_ema": total_ema,
            "gold_lag1": gold_lag1,
            "total_lag1": total_lag1,
            "gold_mom": gold_lag1 - gold_lag2,
            "total_mom": total_lag1 - total_lag2,
            "gold_std3": float(np.std(g_hist)) if len(g_hist) >= 2 else 0.0,
            "total_std3": float(np.std(t_hist)) if len(t_hist) >= 2 else 0.0,
            "log_athletes_lag1": np.log1p(ath_lag1),
            "log_entries_lag1": np.log1p(ent_lag1),
            "sports_count_lag1": sp_lag1,
            "conv_rate_lag1": total_lag1 / (ath_lag1 + 1.0),
            "female_share_lag1": fem_lag1,
            "medal_history_ratio": med_ratio,
            "host_pre": int(r["host_pre"]),
            "host_curr": int(r["host_curr"]),
            "host_post": int(r["host_post"]),
            "boycott": int(r["boycott"]),
            "event_exposure": exp_val,
        })

    return pd.DataFrame(rows)


def fit_base_models(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray):
    """Fit M1 (NB-GLM on log-scaled counts), M2 (Linear RidgeCV), M3 (GBRT) strictly on train."""
    # Columns 0..3 are gold_ema, total_ema, gold_lag1, total_lag1
    # For log-link M1, apply log1p to count-level columns (0..3) so log-link behaves as elasticity model without exponential blowup
    X_tr_log = X_train.copy()
    X_te_log = X_test.copy()
    X_tr_log[:, :4] = np.log1p(np.maximum(0.0, X_tr_log[:, :4]))
    X_te_log[:, :4] = np.log1p(np.maximum(0.0, X_te_log[:, :4]))

    scaler_log = StandardScaler()
    X_tr_ls = scaler_log.fit_transform(X_tr_log)
    X_te_ls = scaler_log.transform(X_te_log)

    scaler_lin = StandardScaler()
    X_tr_s = scaler_lin.fit_transform(X_train)
    X_te_s = scaler_lin.transform(X_test)

    # M1: Negative Binomial GLM (with Poisson dispersion estimate)
    X_tr_sm = sm.add_constant(X_tr_ls, has_constant="add")
    X_te_sm = sm.add_constant(X_te_ls, has_constant="add")
    try:
        pois = sm.GLM(y_train, X_tr_sm, family=sm.families.Poisson()).fit(maxiter=200)
        mu_p = np.clip(pois.fittedvalues, 1e-4, None)
        alpha_hat = float(np.clip(np.mean(((y_train - mu_p) ** 2 - mu_p) / (mu_p ** 2)), 0.05, 1.5))
        nb_mod = sm.GLM(y_train, X_tr_sm, family=sm.families.NegativeBinomial(alpha=alpha_hat)).fit(maxiter=200)
        p1_tr = np.clip(nb_mod.predict(X_tr_sm), 0.0, 150.0)
        p1_te = np.clip(nb_mod.predict(X_te_sm), 0.0, 150.0)
        if np.isnan(p1_te).any() or np.isnan(p1_tr).any():
            raise ValueError("NaN in NB predictions")
    except Exception:
        pr = PoissonRegressor(alpha=1.0, max_iter=2000)
        pr.fit(X_tr_ls, y_train)
        p1_tr = np.clip(pr.predict(X_tr_ls), 0.0, 150.0)
        p1_te = np.clip(pr.predict(X_te_ls), 0.0, 150.0)

    # M2: Regularized RidgeCV (blends log-elasticity & linear trend cleanly with host extrapolation)
    ridge = RidgeCV(alphas=np.logspace(0, 3, 25))
    ridge.fit(X_tr_s, y_train)
    p2_tr = np.clip(ridge.predict(X_tr_s), 0.0, 150.0)
    p2_te = np.clip(ridge.predict(X_te_s), 0.0, 150.0)

    # M3: Gradient Boosting Regressor
    gbr = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        min_samples_leaf=5,
        random_state=SEED,
    )
    gbr.fit(X_tr_s, y_train)
    p3_tr = np.clip(gbr.predict(X_tr_s), 0.0, 150.0)
    p3_te = np.clip(gbr.predict(X_te_s), 0.0, 150.0)

    return np.vstack([p1_tr, p2_tr, p3_tr]).T, np.vstack([p1_te, p2_te, p3_te]).T


def optimize_ensemble_weights(P_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Solve convex combination weights via SLSQP minimizing validation RMSE."""
    def loss_fn(w):
        pred = P_val @ w
        return float(np.mean((y_val - pred) ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * P_val.shape[1]
    res = minimize(loss_fn, np.ones(P_val.shape[1]) / P_val.shape[1], method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rho, _ = spearmanr(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Spearman": float(rho) if np.isfinite(rho) else 0.0,
    }


def run_problem1_medals(gamma: float = 0.65, start_year: int = 1988, save_outputs: bool = True) -> dict:
    ensure_dirs()
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    panel_csy = pd.read_csv(DATA_PROC_DIR / "panel_country_sport_year.csv")
    clean_prog = pd.read_csv(DATA_PROC_DIR / "clean_programs.csv")

    ft = build_feature_table(panel_cy, panel_csy, clean_prog, gamma=gamma, start_year=start_year, include_2028=True)
    val_years = [2012, 2016, 2020, 2024]

    results_summary = {}
    backtest_rows = []
    oof_store = {}
    weights_store = {}

    for target in ["Gold", "Total"]:
        oof_preds = []
        oof_true = []
        oof_meta = []

        for vy in val_years:
            tr_df = ft[ft["Year"] < vy].copy()
            va_df = ft[ft["Year"] == vy].copy()
            _, P_te = fit_base_models(tr_df[FEATURE_COLS].values, tr_df[target].values, va_df[FEATURE_COLS].values)
            oof_preds.append(P_te)
            oof_true.append(va_df[target].values)
            oof_meta.append(va_df[["NOC", "Year", "Gold", "Total"]].copy())

        P_oof = np.vstack(oof_preds)
        y_oof = np.concatenate(oof_true)
        meta_oof = pd.concat(oof_meta, ignore_index=True)

        w = optimize_ensemble_weights(P_oof, y_oof)
        weights_store[target] = w
        ens_oof = P_oof @ w

        for idx, name in enumerate(["M1_NB_GLM", "M2_Ridge_Log", "M3_GBRT"]):
            m = compute_metrics(y_oof, P_oof[:, idx])
            m.update({"Target": target, "Model": name, "Weight": float(w[idx])})
            backtest_rows.append(m)

        m_ens = compute_metrics(y_oof, ens_oof)
        m_ens.update({"Target": target, "Model": "Ensemble_SLSQP", "Weight": 1.0})

        # Heteroscedastic scale estimation on OOF 2012-2020, Conformal calibration on 2024
        mask_cal_fit = meta_oof["Year"] < 2024
        mask_2024 = meta_oof["Year"] == 2024
        res_fit = y_oof[mask_cal_fit] - ens_oof[mask_cal_fit]
        yhat_fit = np.clip(ens_oof[mask_cal_fit], 0.1, None)

        # Fit variance s(y)^2 = a + b*y using non-negative least squares
        def var_loss(ab):
            v = ab[0] + ab[1] * yhat_fit
            return float(np.mean((res_fit ** 2 - v) ** 2))
        ab_res = minimize(var_loss, [0.5, 0.3], bounds=[(0.15, 10.0), (0.02, 5.0)])
        a_hat, b_hat = ab_res.x

        def scale_fn(yhat):
            return np.sqrt(np.clip(a_hat + b_hat * np.clip(yhat, 0.0, None), 0.15, None))

        std_res_2024 = np.abs(y_oof[mask_2024] - ens_oof[mask_2024]) / scale_fn(ens_oof[mask_2024])
        # Also evaluate 2012-2024 PICP using expanding conformal quantile (fit scale & q on < 2024, test on 2024)
        std_res_pre = np.abs(res_fit) / scale_fn(ens_oof[mask_cal_fit])
        q_pre95 = float(np.quantile(std_res_pre, 0.95))
        lo_2024 = np.maximum(0.0, ens_oof[mask_2024] - q_pre95 * scale_fn(ens_oof[mask_2024]))
        hi_2024 = ens_oof[mask_2024] + q_pre95 * scale_fn(ens_oof[mask_2024])
        picp_2024 = float(np.mean((y_oof[mask_2024] >= lo_2024) & (y_oof[mask_2024] <= hi_2024)))
        mpiw_2024 = float(np.mean(hi_2024 - lo_2024))

        # Full conformal quantile across 2012-2024 OOF standardized residuals for 2028
        std_res_all = (y_oof - ens_oof) / scale_fn(ens_oof)
        q_conformal_95 = float(np.quantile(np.abs(std_res_all), 0.95))

        m_ens.update({
            "PICP_2024": picp_2024,
            "MPIW_2024": mpiw_2024,
            "q_conformal_95": q_conformal_95,
            "a_hat": float(a_hat),
            "b_hat": float(b_hat),
        })
        backtest_rows.append(m_ens)

        meta_oof[f"{target}_pred"] = ens_oof
        meta_oof[f"{target}_lo95"] = np.maximum(0.0, ens_oof - q_pre95 * scale_fn(ens_oof))
        meta_oof[f"{target}_hi95"] = ens_oof + q_pre95 * scale_fn(ens_oof)
        oof_store[target] = {
            "meta": meta_oof,
            "scale_fn": scale_fn,
            "std_res_all": std_res_all,
            "q_95": q_conformal_95,
            "m_ens": m_ens,
        }

    # Train on full window [start_year, 2024] and predict 2028
    train_full = ft[ft["Year"] <= 2024].copy()
    test_2028 = ft[ft["Year"] == 2028].copy().reset_index(drop=True)

    _, P_2028_gold = fit_base_models(train_full[FEATURE_COLS].values, train_full["Gold"].values, test_2028[FEATURE_COLS].values)
    _, P_2028_tot = fit_base_models(train_full[FEATURE_COLS].values, train_full["Total"].values, test_2028[FEATURE_COLS].values)

    raw_gold = P_2028_gold @ weights_store["Gold"]
    raw_tot = P_2028_tot @ weights_store["Total"]

    # Conservation calibration (2028 benchmark events = 329, empirical T/G ratio over 2016-2024)
    recent_totals = panel_cy[(panel_cy["Year"].isin([2016, 2020, 2024])) & (panel_cy["is_special_noc"] == 0)].groupby("Year")[["Gold", "Total"]].sum()
    rho_tg = float((recent_totals["Total"] / recent_totals["Gold"]).mean())
    target_gold_sum = 329.0
    target_total_sum = target_gold_sum * rho_tg

    cal_gold = raw_gold * (target_gold_sum / raw_gold.sum())
    cal_tot = raw_tot * (target_total_sum / raw_tot.sum())
    # Enforce T >= G >= 0 and re-normalize slight excess if needed
    cal_gold = np.maximum(0.0, cal_gold)
    cal_tot = np.maximum(cal_gold, cal_tot)

    # Heteroscedastic Residual Bootstrap (B=2000) + Conformal PI
    rng = np.random.default_rng(SEED)
    B = 2000
    g_scale = oof_store["Gold"]["scale_fn"](cal_gold)
    t_scale = oof_store["Total"]["scale_fn"](cal_tot)
    g_res_pool = oof_store["Gold"]["std_res_all"]
    t_res_pool = oof_store["Total"]["std_res_all"]

    # Draw paired residual indices to preserve Gold-Total correlation
    n_pool = len(g_res_pool)
    idx_draw = rng.integers(0, n_pool, size=(B, len(test_2028)))
    # Parametric model estimation jitter (~3% multiplicative) + residual bootstrap
    jitter_g = rng.normal(1.0, 0.035, size=(B, len(test_2028)))
    jitter_t = rng.normal(1.0, 0.035, size=(B, len(test_2028)))

    boot_gold = np.maximum(0.0, cal_gold[None, :] * jitter_g + g_res_pool[idx_draw] * g_scale[None, :])
    boot_tot = np.maximum(boot_gold, cal_tot[None, :] * jitter_t + t_res_pool[idx_draw] * t_scale[None, :])

    q_g = oof_store["Gold"]["q_95"]
    q_t = oof_store["Total"]["q_95"]

    gold_lo = np.maximum(0.0, np.minimum(np.quantile(boot_gold, 0.025, axis=0), cal_gold - q_g * g_scale))
    gold_hi = np.maximum(np.quantile(boot_gold, 0.975, axis=0), cal_gold + q_g * g_scale)
    tot_lo = np.maximum(gold_lo, np.minimum(np.quantile(boot_tot, 0.025, axis=0), cal_tot - q_t * t_scale))
    tot_hi = np.maximum(gold_hi, np.quantile(boot_tot, 0.975, axis=0), cal_tot + q_t * t_scale)

    # 2024 actuals for movers comparison
    act_2024 = panel_cy[(panel_cy["Year"] == 2024) & (panel_cy["is_special_noc"] == 0)].set_index("NOC")[["Gold", "Total"]]
    g_2024 = test_2028["NOC"].map(act_2024["Gold"]).fillna(0).values
    t_2024 = test_2028["NOC"].map(act_2024["Total"]).fillna(0).values

    prob_improve_tot = np.mean(boot_tot > t_2024[None, :], axis=0)
    prob_decline_tot = np.mean(boot_tot < t_2024[None, :], axis=0)

    proj_df = pd.DataFrame({
        "NOC": test_2028["NOC"],
        "Gold_2024": g_2024.astype(int),
        "Total_2024": t_2024.astype(int),
        "Gold_2028_pred": np.round(cal_gold, 2),
        "Gold_2028_round": np.round(cal_gold).astype(int),
        "Gold_2028_lo95": np.round(gold_lo, 2),
        "Gold_2028_hi95": np.round(gold_hi, 2),
        "Total_2028_pred": np.round(cal_tot, 2),
        "Total_2028_round": np.round(cal_tot).astype(int),
        "Total_2028_lo95": np.round(tot_lo, 2),
        "Total_2028_hi95": np.round(tot_hi, 2),
        "Delta_Gold": np.round(cal_gold - g_2024, 2),
        "Delta_Total": np.round(cal_tot - t_2024, 2),
        "P_Improve_Total": np.round(prob_improve_tot, 4),
        "P_Decline_Total": np.round(prob_decline_tot, 4),
        "Host_2028": test_2028["host_curr"].astype(int),
    }).sort_values(["Gold_2028_pred", "Total_2028_pred"], ascending=False).reset_index(drop=True)
    proj_df["Pred_Rank_Gold"] = np.arange(1, len(proj_df) + 1)

    # Constraints verification
    assert (proj_df["Gold_2028_pred"] >= 0).all()
    assert (proj_df["Total_2028_pred"] >= proj_df["Gold_2028_pred"]).all()
    assert abs(cal_gold.sum() - target_gold_sum) < 1e-6
    assert abs(proj_df["Gold_2028_pred"].sum() - target_gold_sum) < 1.5

    backtest_df = pd.DataFrame(backtest_rows)
    movers_up = proj_df[proj_df["Total_2024"] >= 1].sort_values("Delta_Total", ascending=False).head(10).assign(Direction="Improve")
    movers_down = proj_df[proj_df["Total_2024"] >= 3].sort_values("Delta_Total", ascending=True).head(10).assign(Direction="Decline")
    movers_df = pd.concat([movers_up, movers_down], ignore_index=True)

    if save_outputs:
        backtest_df.to_csv(RESULTS_DIR / "p1_backtest_metrics.csv", index=False)
        proj_df.to_csv(RESULTS_DIR / "p1_2028_projections.csv", index=False)
        movers_df.to_csv(RESULTS_DIR / "p1_movers_2024_2028.csv", index=False)

        # Save B=2000 bootstrap Total medal paths for Top 10 NOCs & compute 2028 Rank Volatility
        top10_nocs = proj_df["NOC"].head(10).tolist()
        noc_to_idx = {n: i for i, n in enumerate(test_2028["NOC"].tolist())}
        boot_top10 = pd.DataFrame({n: np.round(boot_tot[:, noc_to_idx[n]], 3) for n in top10_nocs})
        boot_top10.to_csv(RESULTS_DIR / "p1_2028_boot_samples.csv", index=False)

        # Compute simulated ranks across all sovereign NOCs in each of B=2000 bootstrap worlds
        # Rank descending by boot_tot (ties broken by mean)
        ranks_all = np.argsort(-np.argsort(-boot_tot, axis=1), axis=1) + 1
        # Exact rank: number of nations strictly greater + 1
        rank_vol_rows = []
        for n in top10_nocs:
            j = noc_to_idx[n]
            col_tot = boot_tot[:, j][:, None]
            r_vec = 1 + np.sum(boot_tot > col_tot, axis=1)
            rank_vol_rows.append({
                "NOC": n,
                "Median_Rank_Total": int(np.median(r_vec)),
                "P_Rank1": round(float(np.mean(r_vec == 1)), 4),
                "P_Top3": round(float(np.mean(r_vec <= 3)), 4),
                "P_Top5": round(float(np.mean(r_vec <= 5)), 4),
                "P_Top10": round(float(np.mean(r_vec <= 10)), 4),
            })
        pd.DataFrame(rank_vol_rows).to_csv(RESULTS_DIR / "p1_2028_rank_volatility.csv", index=False)

        # Generate Figures 1, 2, 3
        plot_fig1_backtest(oof_store, backtest_df)
        plot_fig2_2028_projections(proj_df)
        plot_fig3_movers(proj_df)

        summary_payload = {
            "weights_gold": [float(x) for x in weights_store["Gold"]],
            "weights_total": [float(x) for x in weights_store["Total"]],
            "rho_total_to_gold": rho_tg,
            "conservation_gold_sum": float(proj_df["Gold_2028_pred"].sum()),
            "conservation_total_sum": float(proj_df["Total_2028_pred"].sum()),
            "backtest_ensemble_gold": oof_store["Gold"]["m_ens"],
            "backtest_ensemble_total": oof_store["Total"]["m_ens"],
            "top10_2028": proj_df.head(10).to_dict("records"),
            "top5_improvers": movers_up.head(5)[["NOC", "Total_2024", "Total_2028_pred", "Delta_Total", "P_Improve_Total"]].to_dict("records"),
            "top5_decliners": movers_down.head(5)[["NOC", "Total_2024", "Total_2028_pred", "Delta_Total", "P_Decline_Total"]].to_dict("records"),
        }
        update_all_results("problem1_medals", summary_payload)
        print("PROBLEM 1A COMPLETED. Gold Ensemble:", oof_store["Gold"]["m_ens"])
        print("PROBLEM 1A COMPLETED. Total Ensemble:", oof_store["Total"]["m_ens"])
        print(proj_df.head(10)[["Pred_Rank_Gold", "NOC", "Gold_2024", "Gold_2028_pred", "Gold_2028_lo95", "Gold_2028_hi95", "Total_2024", "Total_2028_pred", "Total_2028_lo95", "Total_2028_hi95"]].to_string(index=False))

    return {
        "proj_df": proj_df,
        "backtest_df": backtest_df,
        "gold_ens": oof_store["Gold"]["m_ens"],
        "total_ens": oof_store["Total"]["m_ens"],
    }


def plot_fig1_backtest(oof_store: dict, backtest_df: pd.DataFrame) -> None:
    apply_mcm_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # (a) 2024 Out-of-sample Total Medals Actual vs Predicted with 95% PI + Zoom-in Inset
    df24 = oof_store["Total"]["meta"]
    df24 = df24[df24["Year"] == 2024].copy()
    ax = axes[0]
    yerr_lo = np.maximum(0, df24["Total_pred"] - df24["Total_lo95"])
    yerr_hi = np.maximum(0, df24["Total_hi95"] - df24["Total_pred"])
    ax.errorbar(
        df24["Total"], df24["Total_pred"], yerr=[yerr_lo, yerr_hi],
        fmt="o", markersize=4.2, color=PALETTE["navy"], ecolor=PALETTE["light_blue"],
        elinewidth=0.95, capsize=1.8, alpha=0.85, label="NOCs (95% PI)"
    )
    lim = max(df24["Total"].max(), df24["Total_hi95"].max()) * 1.05
    ax.plot([0, lim], [0, lim], linestyle="--", color=PALETTE["crimson"], linewidth=1.3, label="Identity (y = x)")

    # Explicit non-overlapping offsets for top 6 NOCs (fixes GBR vs FRA collision)
    offsets_main = {
        "USA": (-18, 12),
        "CHN": (-18, 11),
        "GBR": (-28, 10),
        "FRA": (12, -14),
        "AUS": (-22, 11),
        "JPN": (12, -10),
    }
    for _, row in df24.sort_values("Total", ascending=False).head(6).iterrows():
        noc = row["NOC"]
        dx, dy = offsets_main.get(noc, (5, 4))
        ax.annotate(
            noc, (row["Total"], row["Total_pred"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3, fontweight="bold", color=PALETTE["dark_text"],
            arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.7),
        )

    m_tot = oof_store["Total"]["m_ens"]
    ax.text(0.04, 0.80, f"OOF $R^2$ = {m_tot['R2']:.3f}\nOOF RMSE = {m_tot['RMSE']:.2f}\n2024 PICP = {m_tot['PICP_2024']:.1%}",
            transform=ax.transAxes, fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F7FA", edgecolor="#CBD2D9"))
    ax.set_xlabel("Actual Total Medals (Paris 2024)")
    ax.set_ylabel("Predicted Total Medals (Out-of-Sample)")
    ax.set_xlim(-3, lim)
    ax.set_ylim(-3, lim)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.77), fontsize=8.3)
    ax.text(-0.12, 1.04, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # Zoom-in Inset in spacious lower-right triangle for 0-36 medal cluster
    axins = ax.inset_axes([0.53, 0.08, 0.43, 0.43])
    sub_in = df24[(df24["Total"] <= 36) & (df24["Total_pred"] <= 38)].copy()
    in_lo = np.maximum(0, sub_in["Total_pred"] - sub_in["Total_lo95"])
    in_hi = np.maximum(0, sub_in["Total_hi95"] - sub_in["Total_pred"])
    axins.errorbar(
        sub_in["Total"], sub_in["Total_pred"], yerr=[in_lo, in_hi],
        fmt="o", markersize=3.3, color=PALETTE["navy"], ecolor=PALETTE["light_blue"],
        elinewidth=0.8, capsize=1.5, alpha=0.85
    )
    axins.plot([0, 38], [0, 38], linestyle="--", color=PALETTE["crimson"], linewidth=1.1)
    inset_offsets = {
        "NED": (-16, 10),
        "KOR": (8, -10),
        "CAN": (-18, 9),
        "NZL": (8, -9),
        "HUN": (-16, 8),
        "BRA": (9, -8),
        "ESP": (8, 6),
    }
    for _, row in sub_in[sub_in["NOC"].isin(inset_offsets.keys())].iterrows():
        dx, dy = inset_offsets[row["NOC"]]
        axins.annotate(
            row["NOC"], (row["Total"], row["Total_pred"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.2, fontweight="bold", color=PALETTE["dark_text"],
            arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.6),
        )
    axins.set_xlim(-1, 37)
    axins.set_ylim(-1, 41)
    axins.set_xticks([0, 10, 20, 30])
    axins.set_yticks([0, 10, 20, 30, 40])
    axins.tick_params(labelsize=7.3)
    axins.set_title("Zoom: 0–36 Medals", fontsize=7.8, fontweight="bold", pad=2)
    axins.set_facecolor("#FAFBFD")
    mark_inset(ax, axins, loc1=2, loc2=3, fc="none", ec="#64748B", lw=0.85, ls="--")

    # (b) Model Comparison RMSE (2012-2024 Expanding-Window OOF)
    ax2 = axes[1]
    sub = backtest_df.copy()
    models = ["M1_NB_GLM", "M2_Ridge_Log", "M3_GBRT", "Ensemble_SLSQP"]
    labels = ["NB-GLM", "Log-Ridge", "GBRT", "SLSQP\nEnsemble"]
    x = np.arange(len(models))
    w = 0.36
    rmse_g = [sub[(sub["Target"] == "Gold") & (sub["Model"] == m)]["RMSE"].iloc[0] for m in models]
    rmse_t = [sub[(sub["Target"] == "Total") & (sub["Model"] == m)]["RMSE"].iloc[0] for m in models]
    b1 = ax2.bar(x - w / 2, rmse_g, width=w, color=PALETTE["amber"], edgecolor="#333333", linewidth=0.6, label="Gold Medals")
    b2 = ax2.bar(x + w / 2, rmse_t, width=w, color=PALETTE["navy"], edgecolor="#333333", linewidth=0.6, label="Total Medals")
    for bar in list(b1) + list(b2):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{bar.get_height():.2f}",
                 ha="center", va="bottom", fontsize=8.2)
    # Highlight ensemble reduction vs best single base learner
    imp_g = (min(rmse_g[:3]) - rmse_g[3]) / min(rmse_g[:3]) * 100
    imp_t = (min(rmse_t[:3]) - rmse_t[3]) / min(rmse_t[:3]) * 100
    ax2.text(0.97, 0.64, f"Ensemble Gain vs. Best Base:\n• Gold RMSE: −{imp_g:.1f}%\n• Total RMSE: −{imp_t:.1f}%",
             transform=ax2.transAxes, ha="right", va="top", fontsize=8.1,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0F9F7", edgecolor=PALETTE["teal"], lw=0.9))
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Out-of-Sample RMSE (Medals)")
    ax2.set_ylim(0, max(rmse_t) * 1.18)
    ax2.legend(loc="upper right")
    ax2.text(-0.12, 1.04, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig1_backtest_performance.pdf")


def plot_fig2_2028_projections(proj_df: pd.DataFrame) -> None:
    apply_mcm_style()
    top15 = proj_df.head(15).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(top15))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), sharey=True)

    # Alternating row shading for readability
    for ax in axes:
        for i in range(0, len(top15), 2):
            ax.axhspan(i - 0.45, i + 0.45, color="#F6F8FA", zorder=0)

    # (a) Gold Projections
    ax = axes[0]
    colors = [PALETTE["crimson"] if h == 1 else PALETTE["amber"] for h in top15["Host_2028"]]
    xerr_lo = np.maximum(0, top15["Gold_2028_pred"] - top15["Gold_2028_lo95"])
    xerr_hi = np.maximum(0, top15["Gold_2028_hi95"] - top15["Gold_2028_pred"])
    for i in range(len(top15)):
        ax.errorbar(top15.loc[i, "Gold_2028_pred"], y[i], xerr=[[xerr_lo.iloc[i]], [xerr_hi.iloc[i]]],
                    fmt="o", color=colors[i], ecolor=colors[i], elinewidth=1.6, capsize=3.2, markersize=6, zorder=3)
        if i >= len(top15) - 4:
            ax.text(top15.loc[i, "Gold_2028_hi95"] + 1.2, y[i], f"{top15.loc[i, 'Gold_2028_pred']:.1f}",
                    va="center", ha="left", fontsize=7.9, fontweight="bold", color=colors[i])
    ax.scatter(top15["Gold_2024"], y, marker="D", s=34, color=PALETTE["slate"], alpha=0.82, zorder=4, label="2024 Actual")
    ax.scatter([], [], marker="o", color=PALETTE["amber"], label="2028 Pred (95% PI)")
    ax.scatter([], [], marker="o", color=PALETTE["crimson"], label="2028 Host (USA)")
    ax.set_yticks(y)
    ax.set_yticklabels(top15["NOC"], fontweight="bold")
    ax.set_xlabel("Gold Medals (Count)")
    ax.set_xlim(-2, top15["Gold_2028_hi95"].max() * 1.12)
    ax.legend(loc="lower right", fontsize=8.6)
    ax.text(-0.12, 1.02, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) Total Projections
    ax2 = axes[1]
    colors2 = [PALETTE["crimson"] if h == 1 else PALETTE["navy"] for h in top15["Host_2028"]]
    terr_lo = np.maximum(0, top15["Total_2028_pred"] - top15["Total_2028_lo95"])
    terr_hi = np.maximum(0, top15["Total_2028_hi95"] - top15["Total_2028_pred"])
    for i in range(len(top15)):
        ax2.errorbar(top15.loc[i, "Total_2028_pred"], y[i], xerr=[[terr_lo.iloc[i]], [terr_hi.iloc[i]]],
                     fmt="o", color=colors2[i], ecolor=colors2[i], elinewidth=1.6, capsize=3.2, markersize=6, zorder=3)
        if i >= len(top15) - 4:
            ax2.text(top15.loc[i, "Total_2028_hi95"] + 2.2, y[i], f"{top15.loc[i, 'Total_2028_pred']:.1f}",
                     va="center", ha="left", fontsize=7.9, fontweight="bold", color=colors2[i])
    ax2.scatter(top15["Total_2024"], y, marker="D", s=34, color=PALETTE["slate"], alpha=0.82, zorder=4, label="2024 Actual")
    ax2.scatter([], [], marker="o", color=PALETTE["navy"], label="2028 Pred (95% PI)")
    ax2.scatter([], [], marker="o", color=PALETTE["crimson"], label="2028 Host (USA)")
    ax2.set_xlabel("Total Medals (Count)")
    ax2.set_xlim(0, top15["Total_2028_hi95"].max() * 1.12)
    ax2.legend(loc="lower right", fontsize=8.6)
    ax2.text(-0.08, 1.02, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig2_2028_medal_projections.pdf")


def plot_fig3_movers(proj_df: pd.DataFrame) -> None:
    apply_mcm_style()
    up = proj_df[proj_df["Total_2024"] >= 1].sort_values("Delta_Total", ascending=False).head(8)
    down = proj_df[proj_df["Total_2024"] >= 3].sort_values("Delta_Total", ascending=True).head(8)
    combined = pd.concat([down, up], ignore_index=True).sort_values("Delta_Total", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.8, 5.5))
    y = np.arange(len(combined))
    xlim_min, xlim_max = combined["Delta_Total"].min() - 6.2, combined["Delta_Total"].max() + 7.0
    ax.axvspan(xlim_min, 0, color="#FDF3F1", alpha=0.65, zorder=0)
    ax.axvspan(0, xlim_max, color="#F0F9F7", alpha=0.65, zorder=0)
    ax.axvline(0, color="#333333", linewidth=1.1)

    colors = [PALETTE["teal"] if d >= 0 else PALETTE["crimson"] for d in combined["Delta_Total"]]
    ax.hlines(y=y, xmin=0, xmax=combined["Delta_Total"], color=colors, linewidth=2.5, alpha=0.90, zorder=2)
    ax.scatter(combined["Delta_Total"], y, color=colors, s=58, zorder=3, edgecolors="white", linewidths=0.6)

    for i, row in combined.iterrows():
        d = row["Delta_Total"]
        p_txt = f"P={row['P_Improve_Total']:.0%}" if d >= 0 else f"P={row['P_Decline_Total']:.0%}"
        label_txt = f"{d:+.1f} ({p_txt})"
        ha = "left" if d >= 0 else "right"
        offset = 0.50 if d >= 0 else -0.50
        ax.text(d + offset, i, label_txt, va="center", ha=ha, fontsize=8.4, color=PALETTE["dark_text"])

    ax.text(xlim_min + 0.8, len(combined) - 0.65, "Projected Decliners (Post-Host Reversion)",
            fontsize=8.6, fontweight="bold", color=PALETTE["crimson"], va="top", ha="left")
    ax.text(xlim_max - 0.8, 0.25, "Projected Rebounders (2028)",
            fontsize=8.6, fontweight="bold", color=PALETTE["teal"], va="bottom", ha="right")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['NOC']} ({r['Total_2024']}→{r['Total_2028_pred']:.1f})" for _, r in combined.iterrows()], fontweight="bold")
    ax.set_xlabel("Projected Total Medal Change (2028 vs. 2024)")
    ax.set_xlim(xlim_min, xlim_max)
    ax.set_ylim(-0.7, len(combined) - 0.2)
    fig.tight_layout()
    save_fig(fig, "fig3_2024_vs_2028_movers.pdf")


if __name__ == "__main__":
    run_problem1_medals()
