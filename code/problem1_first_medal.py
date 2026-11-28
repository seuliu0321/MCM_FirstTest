import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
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


ZERO_FEATURES = [
    "log_athletes_lag1",
    "log_entries_lag1",
    "delta_log_athletes",
    "sports_count_lag1",
    "log_cum_appearances",
    "indiv_share_lag1",
    "female_share_lag1",
]


def build_zero_medal_panel(panel_cy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build discrete-time risk set for zero-medal sovereign NOCs from 1988 to 2028."""
    df = panel_cy[panel_cy["is_special_noc"] == 0].copy().sort_values(["NOC", "Year"]).reset_index(drop=True)
    rec = {(r["NOC"], int(r["Year"])): r for _, r in df.iterrows()}

    # Cumulative prior appearances strictly before Year t
    all_years = sorted(df["Year"].unique())
    rows_hist = []
    for _, r in df[df["Year"] >= 1988].iterrows():
        if int(r["was_zero_before_t"]) != 1:
            continue
        noc = r["NOC"]
        yr = int(r["Year"])
        prev1 = rec.get((noc, yr - 4))
        prev2 = rec.get((noc, yr - 8))
        ath1 = float(prev1["athletes"]) if prev1 is not None else float(r["athletes"]) * 0.8
        ent1 = float(prev1["entries"]) if prev1 is not None else float(r["entries"]) * 0.8
        ath2 = float(prev2["athletes"]) if prev2 is not None else ath1
        sp1 = float(prev1["sports_count"]) if prev1 is not None else float(r["sports_count"])
        ind1 = float(prev1["indiv_share"]) if prev1 is not None else float(r["indiv_share"])
        fem1 = float(prev1["female_share"]) if prev1 is not None else float(r["female_share"])
        cum_app = sum(1 for y in all_years if y < yr and (noc, y) in rec)

        rows_hist.append({
            "NOC": noc,
            "Year": yr,
            "won_first": int(r["won_first_medal_at_t"]),
            "log_athletes_lag1": np.log1p(ath1),
            "log_entries_lag1": np.log1p(ent1),
            "delta_log_athletes": np.log1p(ath1) - np.log1p(ath2),
            "sports_count_lag1": sp1,
            "log_cum_appearances": np.log1p(cum_app),
            "indiv_share_lag1": ind1,
            "female_share_lag1": fem1,
        })

    hist_df = pd.DataFrame(rows_hist)

    # 2028 risk set: sovereign NOCs active in 2024 with first_medal_year > 2024
    df24 = df[(df["Year"] == 2024) & (df["first_medal_year"] > 2024)].copy()
    rows_2028 = []
    for _, r in df24.iterrows():
        noc = r["NOC"]
        prev2 = rec.get((noc, 2020))
        ath1 = float(r["athletes"])
        ent1 = float(r["entries"])
        ath2 = float(prev2["athletes"]) if prev2 is not None else ath1
        cum_app = sum(1 for y in all_years if y <= 2024 and (noc, y) in rec)
        rows_2028.append({
            "NOC": noc,
            "Year": 2028,
            "athletes_2024": int(ath1),
            "entries_2024": int(ent1),
            "sports_2024": int(r["sports_count"]),
            "cum_appearances": int(cum_app),
            "log_athletes_lag1": np.log1p(ath1),
            "log_entries_lag1": np.log1p(ent1),
            "delta_log_athletes": np.log1p(ath1) - np.log1p(ath2),
            "sports_count_lag1": float(r["sports_count"]),
            "log_cum_appearances": np.log1p(cum_app),
            "indiv_share_lag1": float(r["indiv_share"]),
            "female_share_lag1": float(r["female_share"]),
        })
    risk_2028 = pd.DataFrame(rows_2028)
    return hist_df, risk_2028


def fit_and_calibrate_lr(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, prior_rate: float) -> np.ndarray:
    """Fit L2 Logistic Regression and shift intercept to match historical hazard rate (prior calibration)."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Use L2 LogisticRegression without distorting base rate, or calibrate logit intercept to historical base rate
    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED)
    lr.fit(X_tr_s, y_tr)

    # Prior offset adjustment on log-odds so mean predicted probability matches empirical hazard rate
    logits_tr = lr.decision_function(X_tr_s)
    logits_te = lr.decision_function(X_te_s)

    # Find scalar shift delta_b s.t. mean(sigmoid(logits_tr + delta_b)) == prior_rate
    lo, hi = -10.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        p_mean = float(np.mean(1.0 / (1.0 + np.exp(-(logits_tr + mid)))))
        if p_mean < prior_rate:
            lo = mid
        else:
            hi = mid
    delta_b = 0.5 * (lo + hi)
    p_te = 1.0 / (1.0 + np.exp(-(logits_te + delta_b)))
    return np.clip(p_te, 1e-4, 0.95)


def poisson_binomial_pmf(probs: np.ndarray) -> np.ndarray:
    """Exact O(N^2) dynamic programming for Poisson-Binomial distribution."""
    n = len(probs)
    dp = np.zeros(n + 1, dtype=float)
    dp[0] = 1.0
    for p in probs:
        # Reverse update in-place or copy
        dp_next = np.zeros(n + 1, dtype=float)
        dp_next[0] = dp[0] * (1.0 - p)
        dp_next[1:] = dp[1:] * (1.0 - p) + dp[:-1] * p
        dp = dp_next
    return dp / dp.sum()


def run_problem1_first_medal() -> dict:
    ensure_dirs()
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    hist_df, risk_2028 = build_zero_medal_panel(panel_cy)

    val_years = [2012, 2016, 2020, 2024]
    oof_probs, oof_true, bt_rows = [], [], []
    for vy in val_years:
        tr = hist_df[hist_df["Year"] < vy]
        va = hist_df[hist_df["Year"] == vy]
        prior = float(tr["won_first"].mean())
        p_va = fit_and_calibrate_lr(tr[ZERO_FEATURES].values, tr["won_first"].values, va[ZERO_FEATURES].values, prior)
        oof_probs.append(p_va)
        oof_true.append(va["won_first"].values)
        bt_rows.append({
            "Year": vy,
            "Risk_Set_Size": int(len(va)),
            "Actual_Breakthroughs": int(va["won_first"].sum()),
            "Expected_Breakthroughs": float(np.sum(p_va)),
            "AUC": float(roc_auc_score(va["won_first"].values, p_va)) if va["won_first"].sum() > 0 else np.nan,
            "Brier": float(brier_score_loss(va["won_first"].values, p_va)),
        })

    y_oof = np.concatenate(oof_true)
    p_oof = np.concatenate(oof_probs)
    oof_auc = float(roc_auc_score(y_oof, p_oof))
    oof_brier = float(brier_score_loss(y_oof, p_oof))
    oof_logloss = float(log_loss(y_oof, p_oof))

    # Full fit on 1988-2024 and predict 2028
    # Use recent modern post-Cold-War hazard rate (2000-2024) as realistic prior for 2028
    modern_prior = float(hist_df[hist_df["Year"] >= 2000]["won_first"].mean())
    p_2028 = fit_and_calibrate_lr(
        hist_df[ZERO_FEATURES].values, hist_df["won_first"].values, risk_2028[ZERO_FEATURES].values, modern_prior
    )
    risk_2028["P_First_Medal"] = np.round(p_2028, 4)
    risk_2028["Odds_For"] = np.round(p_2028 / (1.0 - p_2028), 4)
    risk_2028["Odds_Against_Str"] = [f"{(1-p)/p:.1f} : 1" for p in p_2028]
    risk_2028 = risk_2028.sort_values("P_First_Medal", ascending=False).reset_index(drop=True)
    risk_2028["Rank"] = np.arange(1, len(risk_2028) + 1)

    # Exact Poisson-Binomial DP
    pmf = poisson_binomial_pmf(p_2028)
    ks = np.arange(len(pmf))
    exp_k = float(np.sum(ks * pmf))
    var_k = float(np.sum(((ks - exp_k) ** 2) * pmf))
    sd_k = float(np.sqrt(var_k))
    cdf = np.cumsum(pmf)
    ci_lo = int(ks[np.searchsorted(cdf, 0.025)])
    ci_hi = int(ks[np.searchsorted(cdf, 0.975)])
    mode_k = int(ks[np.argmax(pmf)])

    # Monte Carlo Verification (M = 100,000)
    rng = np.random.default_rng(SEED)
    M = 100_000
    draws = rng.random((M, len(p_2028))) < p_2028[None, :]
    mc_counts = draws.sum(axis=1)
    mc_mean = float(np.mean(mc_counts))
    mc_var = float(np.var(mc_counts))
    assert abs(mc_mean - exp_k) < 0.05 and abs(mc_var - var_k) < 0.05, "DP vs MC mismatch"
    mc_pmf = np.bincount(mc_counts, minlength=len(pmf)) / M

    pmf_df = pd.DataFrame({
        "k_countries": ks[:16],
        "PMF_Exact_DP": np.round(pmf[:16], 6),
        "PMF_MC_100k": np.round(mc_pmf[:16], 6),
        "CDF": np.round(cdf[:16], 6),
        "Prob_At_Least_k": np.round(1.0 - np.concatenate([[0.0], cdf[:15]]), 6),
    })
    pmf_df["Odds_At_Least_k"] = np.round(pmf_df["Prob_At_Least_k"] / np.clip(1.0 - pmf_df["Prob_At_Least_k"], 1e-9, None), 3)

    risk_2028.to_csv(RESULTS_DIR / "p1_first_medal_probs.csv", index=False)
    pmf_df.to_csv(RESULTS_DIR / "p1_first_medal_pmf.csv", index=False)
    pd.DataFrame(bt_rows).to_csv(RESULTS_DIR / "p1_first_medal_backtest.csv", index=False)

    plot_fig4_first_medal(pmf_df, risk_2028, exp_k, ci_lo, ci_hi)

    p_ge_3 = float(pmf[3:].sum())
    p_ge_4 = float(pmf[4:].sum())
    payload = {
        "zero_medal_risk_set_2028": int(len(risk_2028)),
        "modern_empirical_hazard_rate": modern_prior,
        "oof_auc": oof_auc,
        "oof_brier": oof_brier,
        "oof_logloss": oof_logloss,
        "backtest_by_year": bt_rows,
        "expected_first_medal_2028": exp_k,
        "sd_first_medal_2028": sd_k,
        "mode_first_medal_2028": mode_k,
        "ci95_first_medal_2028": [ci_lo, ci_hi],
        "mc_mean": mc_mean,
        "mc_var": mc_var,
        "dp_var": var_k,
        "prob_at_least_3": p_ge_3,
        "odds_at_least_3": p_ge_3 / (1.0 - p_ge_3),
        "prob_at_least_4": p_ge_4,
        "odds_at_least_4": p_ge_4 / (1.0 - p_ge_4),
        "top10_candidates": risk_2028.head(10)[["Rank", "NOC", "athletes_2024", "sports_2024", "P_First_Medal", "Odds_For", "Odds_Against_Str"]].to_dict("records"),
    }
    update_all_results("problem1_first_medal", payload)
    print(f"PROBLEM 1B COMPLETED: N={len(risk_2028)}, E[K]={exp_k:.2f} (95% CI [{ci_lo}, {ci_hi}]), Mode={mode_k}, OOF AUC={oof_auc:.3f}")
    print(risk_2028.head(10)[["Rank", "NOC", "athletes_2024", "sports_2024", "P_First_Medal", "Odds_Against_Str"]].to_string(index=False))
    return payload


def plot_fig4_first_medal(pmf_df: pd.DataFrame, risk_2028: pd.DataFrame, exp_k: float, ci_lo: int, ci_hi: int) -> None:
    apply_mcm_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # (a) Poisson-Binomial PMF vs MC
    ax = axes[0]
    sub = pmf_df[pmf_df["k_countries"] <= 11].copy()
    colors = [PALETTE["navy"] if (ci_lo <= k <= ci_hi) else PALETTE["light_gray"] for k in sub["k_countries"]]
    ax.bar(sub["k_countries"], sub["PMF_Exact_DP"], color=colors, edgecolor="#333333", linewidth=0.7, label="Exact DP PMF (95% CI shaded)")
    ax.plot(sub["k_countries"], sub["PMF_MC_100k"], "o--", color=PALETTE["crimson"], markersize=4.8, linewidth=1.2, label="Monte Carlo (100k trials)")
    ax.axvline(exp_k, color=PALETTE["amber"], linestyle="-", linewidth=1.8, label=f"Mean E[K] = {exp_k:.2f}")
    for _, r in sub.iterrows():
        if r["PMF_Exact_DP"] >= 0.02:
            ax.text(r["k_countries"], r["PMF_Exact_DP"] + 0.006, f"{r['PMF_Exact_DP']:.1%}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(sub["k_countries"])
    ax.set_xlabel("Number of First-Time Medalist Countries in 2028 (K)")
    ax.set_ylabel("Probability Mass P(K = k)")
    ax.set_ylim(0, sub["PMF_Exact_DP"].max() * 1.22)
    ax.legend(loc="upper right", fontsize=8.4)
    ax.text(-0.12, 1.04, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) Top 12 Candidates
    ax2 = axes[1]
    top12 = risk_2028.head(12).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(top12))
    bars = ax2.barh(y, top12["P_First_Medal"] * 100.0, color=PALETTE["teal"], edgecolor="#333333", linewidth=0.6, height=0.65)
    for i, r in top12.iterrows():
        ax2.text(r["P_First_Medal"] * 100.0 + 0.35, i, f"{r['P_First_Medal']:.1%} ({r['Odds_Against_Str']})",
                 va="center", ha="left", fontsize=8.1, color=PALETTE["dark_text"])
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['NOC']} (n={r['athletes_2024']})" for _, r in top12.iterrows()], fontweight="bold")
    ax2.set_xlabel("First-Medal Breakthrough Probability (%)")
    ax2.set_xlim(0, top12["P_First_Medal"].max() * 100.0 * 1.45)
    ax2.text(-0.12, 1.04, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig4_first_medal_distribution.pdf")


if __name__ == "__main__":
    run_problem1_first_medal()
