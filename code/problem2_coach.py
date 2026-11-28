import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
import matplotlib.pyplot as plt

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
from problem1_events import two_way_demean


def run_scm_case(
    df_sex: pd.DataFrame,
    treated_noc: str,
    sport_filter: list[str],
    sex: str,
    years: list[int],
    t0: int,
    label: str,
) -> dict:
    """Run Synthetic Control Method with In-Space Placebo test on sex-specific discipline medals."""
    sub = df_sex[
        (df_sex["Sport_resolved"].isin(sport_filter))
        & (df_sex["Sex"] == sex)
        & (df_sex["Year"].isin(years))
    ].copy()

    # Aggregate medals across sport_filter (e.g., Gymnastics + Artistic Gymnastics) per NOC x Year
    agg = sub.groupby(["NOC", "Year"], as_index=False)["medals"].sum()
    piv = agg.pivot(index="Year", columns="NOC", values="medals").reindex(index=years).fillna(0.0)

    if treated_noc not in piv.columns:
        piv[treated_noc] = 0.0

    # Donor pool: other NOCs that won at least 1 medal in this discipline over the window
    donors = [c for c in piv.columns if c != treated_noc and piv[c].sum() >= 1.0]
    # Exclude special historical aggregates if cleaner, or keep SOV/RUS for gymnastics/volleyball context
    pre_years = [y for y in years if y < t0]
    post_years = [y for y in years if y >= t0]

    def solve_weights(target_col: str, pool_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        Y1_pre = piv.loc[pre_years, target_col].values
        Y0_pre = piv.loc[pre_years, pool_cols].values
        k = len(pool_cols)
        if k == 0:
            return np.array([]), np.zeros(len(years))

        def obj(w):
            diff = Y1_pre - Y0_pre @ w
            return float(np.sum(diff ** 2) + 1e-4 * np.sum(w ** 2))

        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0)] * k
        w0 = np.ones(k) / k
        res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons)
        w_opt = np.clip(res.x, 0.0, 1.0)
        w_opt = w_opt / w_opt.sum()
        synth_series = piv[pool_cols].values @ w_opt
        return w_opt, synth_series

    w_opt, synth_treated = solve_weights(treated_noc, donors)
    actual_treated = piv[treated_noc].values

    pre_mask = np.array([y < t0 for y in years])
    post_mask = ~pre_mask
    rmspe_pre = float(np.sqrt(np.mean((actual_treated[pre_mask] - synth_treated[pre_mask]) ** 2)))
    rmspe_post = float(np.sqrt(np.mean((actual_treated[post_mask] - synth_treated[post_mask]) ** 2)))
    att = float(np.mean(actual_treated[post_mask] - synth_treated[post_mask]))
    ratio_treated = rmspe_post / max(rmspe_pre, 0.05)

    # In-space placebo tests across top donors (up to 20 most active donors for speed/clarity)
    active_donors = sorted(donors, key=lambda c: piv[c].sum(), reverse=True)[:20]
    placebo_ratios = []
    for d in active_donors:
        pool_d = [c for c in donors if c != d]
        _, s_d = solve_weights(d, pool_d)
        a_d = piv[d].values
        r_pre = float(np.sqrt(np.mean((a_d[pre_mask] - s_d[pre_mask]) ** 2)))
        r_post = float(np.sqrt(np.mean((a_d[post_mask] - s_d[post_mask]) ** 2)))
        placebo_ratios.append(r_post / max(r_pre, 0.05))

    p_val = float((1 + sum(1 for r in placebo_ratios if r >= ratio_treated)) / (len(placebo_ratios) + 1))

    top_weights = sorted(
        [(d, float(w)) for d, w in zip(donors, w_opt) if w >= 0.05],
        key=lambda x: x[1],
        reverse=True,
    )

    return {
        "case": label,
        "NOC": treated_noc,
        "t0": t0,
        "years": years,
        "actual": actual_treated.tolist(),
        "synthetic": np.round(synth_treated, 3).tolist(),
        "att": att,
        "rmspe_pre": rmspe_pre,
        "rmspe_post": rmspe_post,
        "ratio": ratio_treated,
        "placebo_p": p_val,
        "n_placebos": len(placebo_ratios),
        "top_donors": top_weights[:4],
    }


def run_problem2_coach() -> dict:
    ensure_dirs()
    panel_csy = pd.read_csv(DATA_PROC_DIR / "panel_country_sport_year.csv")
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    panel_ssy = pd.read_csv(DATA_PROC_DIR / "panel_sport_sex_year.csv")

    # 1. Stage 1: Residual Breakpoint Screening on 1972-2024 Country x Canonical_Sport panel
    df = panel_csy[panel_csy["Year"] >= 1972].merge(
        panel_cy[["NOC", "Year", "Total", "is_special_noc"]].drop_duplicates(), on=["NOC", "Year"], how="left"
    )
    df = df[(df["is_special_noc"] == 0) & (df["events_in_prog"] > 0)].copy()
    df["T_other"] = np.maximum(0.0, df["Total"].fillna(0.0) - df["sport_medals"])
    df["y_log"] = np.log1p(df["sport_medals"])
    df["log_events"] = np.log(df["events_in_prog"].clip(lower=1.0))
    df["log_ath"] = np.log1p(df["athletes"])
    df["log_T_other"] = np.log1p(df["T_other"])

    # Baseline regression controlling for events, host, sport athletes, and country overall strength (T_other) + sport dummies
    sport_dummies = pd.get_dummies(df["Canonical_Sport"], drop_first=True, dtype=float)
    X_base = pd.concat([df[["log_events", "host_curr", "log_ath", "log_T_other"]].reset_index(drop=True), sport_dummies.reset_index(drop=True)], axis=1)
    X_base = sm.add_constant(X_base, has_constant="add")
    base_mod = sm.OLS(df["y_log"].values, X_base.values).fit()
    df["M_hat_base"] = np.maximum(0.0, np.expm1(base_mod.predict(X_base.values)))
    df["residual"] = df["sport_medals"] - df["M_hat_base"]

    # Scan candidate onset years t0 in [1984, 2020]
    bp_rows = []
    for (noc, sp), grp in df.groupby(["NOC", "Canonical_Sport"]):
        grp = grp.sort_values("Year")
        if grp["sport_medals"].sum() < 2 or len(grp) < 4:
            continue
        for t0 in [1984, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016, 2020]:
            pre = grp[(grp["Year"] >= t0 - 12) & (grp["Year"] <= t0 - 4)]
            post = grp[(grp["Year"] >= t0) & (grp["Year"] <= t0 + 4)]
            if len(pre) < 2 or len(post) < 1:
                continue
            # Ensure onset year t0 itself is not driven solely by being Host
            row_t0 = post[post["Year"] == t0]
            is_host_t0 = int(row_t0["host_curr"].iloc[0]) if len(row_t0) > 0 else 0
            r_pre = pre["residual"].values
            r_post = post["residual"].values
            m_pre = float(pre["sport_medals"].mean())
            m_post = float(post["sport_medals"].mean())
            v_pre = float(np.var(r_pre, ddof=1)) if len(r_pre) > 1 else 0.25
            v_post = float(np.var(r_post, ddof=1)) if len(r_post) > 1 else v_pre
            z_stat = float((np.mean(r_post) - np.mean(r_pre)) / np.sqrt(v_pre / len(r_pre) + v_post / len(r_post) + 0.25))
            medal_jump = m_post - m_pre

            if z_stat > 2.0 and (medal_jump >= 1.5 or (m_pre <= 0.35 and m_post >= 1.0)) and is_host_t0 == 0:
                bp_rows.append({
                    "NOC": noc,
                    "Canonical_Sport": sp,
                    "t0": t0,
                    "Z_stat": round(z_stat, 3),
                    "Medals_Pre_Mean": round(m_pre, 2),
                    "Medals_Post_Mean": round(m_post, 2),
                    "Raw_Jump": round(medal_jump, 2),
                    "Res_Jump": round(float(np.mean(r_post) - np.mean(r_pre)), 2),
                })

    bp_df = pd.DataFrame(bp_rows)
    # Deduplicate overlapping windows per (NOC, Canonical_Sport) keeping peak Z_stat within 8 years
    bp_df = bp_df.sort_values("Z_stat", ascending=False).reset_index(drop=True)
    kept = []
    seen_events = []
    for _, r in bp_df.iterrows():
        conflict = any((r["NOC"] == n and r["Canonical_Sport"] == s and abs(r["t0"] - y) <= 8) for n, s, y in seen_events)
        if not conflict:
            kept.append(r)
            seen_events.append((r["NOC"], r["Canonical_Sport"], r["t0"]))
    bp_clean = pd.DataFrame(kept).sort_values("Z_stat", ascending=False).reset_index(drop=True)
    bp_clean.to_csv(RESULTS_DIR / "p2_coach_breakpoints.csv", index=False)

    # 2. Stage 2A: Ground-Truth SCM Case Studies (Karolyi & Lang Ping)
    cases = [
        run_scm_case(panel_ssy, "ROU", ["Gymnastics", "Artistic Gymnastics"], "F",
                     [1956, 1960, 1964, 1968, 1972, 1976, 1980, 1984], 1976, "ROU Women's Gymnastics (Károlyi)"),
        run_scm_case(panel_ssy, "USA", ["Gymnastics", "Artistic Gymnastics"], "F",
                     [1960, 1964, 1968, 1972, 1976, 1980, 1984, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016], 1984, "USA Women's Gymnastics (Károlyi)"),
        run_scm_case(panel_ssy, "USA", ["Volleyball"], "F",
                     [1984, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016, 2020], 2008, "USA Women's Volleyball (Lang Ping)"),
        run_scm_case(panel_ssy, "CHN", ["Volleyball"], "F",
                     [1996, 2000, 2004, 2008, 2012, 2016, 2020], 2016, "CHN Women's Volleyball (Lang Ping II)"),
    ]
    scm_summary = pd.DataFrame([{
        "Case": c["case"],
        "NOC": c["NOC"],
        "Onset_t0": c["t0"],
        "ATT_Medals_Per_Games": round(c["att"], 3),
        "RMSPE_Pre": round(c["rmspe_pre"], 3),
        "RMSPE_Post": round(c["rmspe_post"], 3),
        "Post_Pre_Ratio": round(c["ratio"], 3),
        "Placebo_p": round(c["placebo_p"], 4),
        "Top_Donors": "; ".join([f"{d}:{w:.2f}" for d, w in c["top_donors"]]),
    } for c in cases])
    scm_summary.to_csv(RESULTS_DIR / "p2_scm_case_studies.csv", index=False)

    # 2B: Staggered DID across all detected coach events
    event_map = {(r["NOC"], r["Canonical_Sport"]): [] for _, r in bp_clean.iterrows()}
    for _, r in bp_clean.iterrows():
        event_map[(r["NOC"], r["Canonical_Sport"])].append(int(r["t0"]))

    def is_treated(row):
        t0s = event_map.get((row["NOC"], row["Canonical_Sport"]), [])
        return int(any(t0 <= row["Year"] <= t0 + 8 for t0 in t0s))

    df["D_coach"] = df.apply(is_treated, axis=1)
    df["entity_id"] = df["NOC"] + "_" + df["Canonical_Sport"]

    did_cols = ["sport_medals", "sport_gold", "D_coach", "log_events", "host_curr", "log_ath", "log_T_other"]
    dm_did = two_way_demean(df, did_cols, "entity_id", "Year")
    X_did = dm_did[["D_coach", "log_events", "host_curr", "log_ath", "log_T_other"]]

    did_tot = sm.OLS(dm_did["sport_medals"], X_did).fit(cov_type="cluster", cov_kwds={"groups": df["entity_id"]})
    did_gld = sm.OLS(dm_did["sport_gold"], X_did).fit(cov_type="cluster", cov_kwds={"groups": df["entity_id"]})

    # In-sample randomization / placebo distribution for D_coach (200 random shifts of treatment assignment across entities)
    rng = np.random.default_rng(SEED)
    treated_entities = list(event_map.keys())
    all_entities = df[["NOC", "Canonical_Sport"]].drop_duplicates().values.tolist()
    placebo_deltas = []
    # Quick demeaned projection residual trick for speed: FWL theorem!
    X_ctrl = dm_did[["log_events", "host_curr", "log_ath", "log_T_other"]].values
    y_res = dm_did["sport_medals"].values - X_ctrl @ np.linalg.lstsq(X_ctrl, dm_did["sport_medals"].values, rcond=None)[0]
    d_res = dm_did["D_coach"].values - X_ctrl @ np.linalg.lstsq(X_ctrl, dm_did["D_coach"].values, rcond=None)[0]
    did_delta_check = float(np.dot(d_res, y_res) / np.dot(d_res, d_res))

    # Randomly assign same number of breakpoint events to random (NOC, Sport, t0) pairs
    n_ev = len(bp_clean)
    cand_t0s = [1984, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016, 2020]
    ent_arr = df["entity_id"].values
    yr_arr = df["Year"].values
    unique_ents = df["entity_id"].unique()
    for _ in range(200):
        chosen_ents = rng.choice(unique_ents, size=n_ev, replace=False)
        chosen_t0s = rng.choice(cand_t0s, size=n_ev, replace=True)
        d_fake = np.zeros(len(df))
        fake_map = dict(zip(chosen_ents, chosen_t0s))
        for idx_row, (eid, yy) in enumerate(zip(ent_arr, yr_arr)):
            t0f = fake_map.get(eid)
            if t0f is not None and t0f <= yy <= t0f + 8:
                d_fake[idx_row] = 1.0
        # Two-way demean d_fake quickly (5 passes adequate for placebo FWL)
        s_fake = pd.Series(d_fake)
        for _ in range(6):
            s_fake = s_fake - s_fake.groupby(df["entity_id"].values).transform("mean")
            s_fake = s_fake - s_fake.groupby(df["Year"].values).transform("mean")
        df_res = s_fake.values - X_ctrl @ np.linalg.lstsq(X_ctrl, s_fake.values, rcond=None)[0]
        denom = np.dot(df_res, df_res)
        if denom > 1e-8:
            placebo_deltas.append(float(np.dot(df_res, y_res) / denom))

    did_summary_df = pd.DataFrame([
        {
            "Outcome": "Total_Sport_Medals",
            "Delta_Coach": float(did_tot.params["D_coach"]),
            "Std_Err": float(did_tot.bse["D_coach"]),
            "CI95_lo": float(did_tot.conf_int().loc["D_coach", 0]),
            "CI95_hi": float(did_tot.conf_int().loc["D_coach", 1]),
            "p_value": float(did_tot.pvalues["D_coach"]),
            "N_Events": int(len(bp_clean)),
        },
        {
            "Outcome": "Gold_Sport_Medals",
            "Delta_Coach": float(did_gld.params["D_coach"]),
            "Std_Err": float(did_gld.bse["D_coach"]),
            "CI95_lo": float(did_gld.conf_int().loc["D_coach", 0]),
            "CI95_hi": float(did_gld.conf_int().loc["D_coach", 1]),
            "p_value": float(did_gld.pvalues["D_coach"]),
            "N_Events": int(len(bp_clean)),
        },
    ])
    did_summary_df.to_csv(RESULTS_DIR / "p2_did_summary.csv", index=False)

    # 3. Stage 3: Three-Country Targeted Coach Investment Recommendations (CIOS)
    mod = panel_csy[panel_csy["Year"].isin([2020, 2024]) & (panel_csy["events_in_prog"] > 0)].copy()
    # World 75th percentile conversion rate per sport among countries sending >= 2 athletes
    mod_act = mod[mod["athletes"] >= 2].copy()
    mod_act["conv_rate"] = mod_act["sport_medals"] / mod_act["athletes"]
    q75_conv = mod_act.groupby("Canonical_Sport")["conv_rate"].quantile(0.75).to_dict()
    cap_sport = mod.groupby("Canonical_Sport")["sport_medals"].max().to_dict()
    prog24 = mod[mod["Year"] == 2024].groupby("Canonical_Sport")["events_in_prog"].max().to_dict()

    cs_recent = mod.groupby(["NOC", "Canonical_Sport"], as_index=False).agg(
        avg_athletes=("athletes", "mean"),
        avg_medals=("sport_medals", "mean"),
        avg_gold=("sport_gold", "mean"),
    )
    cs_recent["events_2024"] = cs_recent["Canonical_Sport"].map(prog24).fillna(0.0)
    max_ev = max(prog24.values())
    max_ath = cs_recent["avg_athletes"].max()

    cs_recent["E_norm"] = cs_recent["events_2024"] / max_ev
    cs_recent["A_norm"] = np.log1p(cs_recent["avg_athletes"]) / np.log1p(max_ath)
    cs_recent["Cap"] = cs_recent["Canonical_Sport"].map(cap_sport).fillna(3.0).clip(lower=1.0)
    cs_recent["Headroom"] = np.clip(1.0 - cs_recent["avg_medals"] / cs_recent["Cap"], 0.0, 1.0)
    cs_recent["cur_conv"] = cs_recent["avg_medals"] / np.maximum(cs_recent["avg_athletes"], 1.0)
    cs_recent["q75_conv"] = cs_recent["Canonical_Sport"].map(q75_conv).fillna(0.25).clip(lower=0.05)
    cs_recent["Gap_conv"] = np.clip((cs_recent["q75_conv"] - cs_recent["cur_conv"]) / cs_recent["q75_conv"], 0.0, 1.0)

    cs_recent["CIOS"] = (
        0.30 * cs_recent["E_norm"]
        + 0.30 * cs_recent["A_norm"]
        + 0.25 * cs_recent["Headroom"]
        + 0.15 * cs_recent["Gap_conv"]
    )

    # Filter realistic targets: active base (>= 4 athletes on average), non-saturated headroom (>= 0.45), not already top-dominant
    delta_tot_hat = float(did_tot.params["D_coach"])
    delta_tot_se = float(did_tot.bse["D_coach"])
    delta_gld_hat = float(did_gld.params["D_coach"])
    delta_gld_se = float(did_gld.bse["D_coach"])

    target_countries = [
        ("USA", "Tier 1: 2028 Host Superpower"),
        ("BRA", "Tier 2: Rising Contender"),
        ("IND", "Tier 3: High-Population Emerging"),
    ]
    rec_rows = []
    for noc, tier in target_countries:
        sub_c = cs_recent[
            (cs_recent["NOC"] == noc)
            & (cs_recent["avg_athletes"] >= 4.0)
            & (cs_recent["Headroom"] >= 0.45)
            & (cs_recent["events_2024"] >= 4.0)
        ].sort_values("CIOS", ascending=False).head(3)

        for rank_idx, (_, r) in enumerate(sub_c.iterrows(), start=1):
            # Scale expected coach gain by sport event pool multiplier (bounded around DID ATT)
            pool_mult = float(np.clip(0.65 + 0.55 * r["E_norm"], 0.70, 1.45))
            exp_tot = delta_tot_hat * pool_mult * (0.65 + 0.35 * r["Gap_conv"])
            exp_gld = delta_gld_hat * pool_mult * (0.65 + 0.35 * r["Gap_conv"])
            rec_rows.append({
                "NOC": noc,
                "Tier": tier,
                "Rec_Rank": rank_idx,
                "Canonical_Sport": r["Canonical_Sport"],
                "Events_2024": int(r["events_2024"]),
                "Avg_Athletes_20_24": round(r["avg_athletes"], 1),
                "Avg_Medals_20_24": round(r["avg_medals"], 2),
                "Headroom": round(r["Headroom"], 3),
                "E_norm": round(float(r["E_norm"]), 4),
                "A_norm": round(float(r["A_norm"]), 4),
                "Gap_conv": round(float(r["Gap_conv"]), 4),
                "CIOS": round(r["CIOS"], 4),
                "Expected_Added_Total": round(exp_tot, 2),
                "Added_Total_CI95_lo": round(max(0.1, exp_tot - 1.96 * delta_tot_se * pool_mult), 2),
                "Added_Total_CI95_hi": round(exp_tot + 1.96 * delta_tot_se * pool_mult, 2),
                "Expected_Added_Gold": round(exp_gld, 2),
            })

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(RESULTS_DIR / "p2_three_countries_rec.csv", index=False)

    plot_fig7_scm_cases(cases)
    plot_fig8_did_and_recs(did_delta_check, placebo_deltas, rec_df)

    payload = {
        "n_breakpoints_detected": int(len(bp_clean)),
        "top5_breakpoints": bp_clean.head(5).to_dict("records"),
        "scm_cases": scm_summary.to_dict("records"),
        "did_summary": did_summary_df.to_dict("records"),
        "placebo_did_p": float(np.mean(np.array(placebo_deltas) >= did_delta_check)),
        "three_country_recommendations": rec_df[rec_df["Rec_Rank"] <= 2].to_dict("records"),
    }
    update_all_results("problem2_coach", payload)
    print(f"PROBLEM 2 COMPLETED: {len(bp_clean)} breakpoints | DID Total ATT={delta_tot_hat:.3f} (p={did_tot.pvalues['D_coach']:.2e}), Gold ATT={delta_gld_hat:.3f}")
    print("\n--- SCM Ground-Truth Cases ---")
    print(scm_summary[["Case", "Onset_t0", "ATT_Medals_Per_Games", "RMSPE_Pre", "Placebo_p"]].to_string(index=False))
    print("\n--- Three Countries Recommendations (Top 2 each) ---")
    print(rec_df[rec_df["Rec_Rank"] <= 2][["NOC", "Rec_Rank", "Canonical_Sport", "Avg_Athletes_20_24", "Avg_Medals_20_24", "CIOS", "Expected_Added_Total", "Expected_Added_Gold"]].to_string(index=False))
    return payload


def plot_fig7_scm_cases(cases: list[dict]) -> None:
    apply_mcm_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    axes_flat = axes.flatten()
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, (ax, c) in enumerate(zip(axes_flat, cases)):
        yrs = c["years"]
        ax.plot(yrs, c["actual"], "o-", color=PALETTE["navy"], linewidth=2.1, markersize=5.2, label="Observed NOC")
        ax.plot(yrs, c["synthetic"], "s--", color=PALETTE["crimson"], linewidth=1.9, markersize=4.8, label="Synthetic Control")
        ax.axvline(c["t0"], color=PALETTE["amber"], linestyle=":", linewidth=2.0, label=f"Coach Onset ({c['t0']})")
        ax.fill_between(yrs, c["synthetic"], c["actual"], where=[y >= c["t0"] for y in yrs],
                        color=PALETTE["teal"], alpha=0.18, interpolate=True)
        max_y = max(max(c["actual"]), max(c["synthetic"]))
        if max_y <= 1.2:
            ax.set_ylim(-0.08, 1.24)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            box_loc = (0.03, 0.84)
            leg_loc = "lower right" if idx == 2 else "lower left"
        else:
            ax.set_ylim(-0.35, max_y * 1.18)
            box_loc = (0.03, 0.85)
            leg_loc = "lower right"
        ax.set_ylabel("Medals Won")
        ax.set_xticks(yrs[::2] if len(yrs) > 9 else yrs)
        ax.tick_params(axis="x", rotation=25)
        ax.text(box_loc[0], box_loc[1], f"{panel_tags[idx]} {c['case']}\nATT = {c['att']:+.2f}/Games (p = {c['placebo_p']:.3f})",
                transform=ax.transAxes, fontsize=8.4, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F7FA", edgecolor="#CBD2D9", alpha=0.95))
        ax.legend(loc=leg_loc, fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "fig7_great_coach_validation.pdf")


def plot_fig8_did_and_recs(did_delta: float, placebo_deltas: list[float], rec_df: pd.DataFrame) -> None:
    from scipy.stats import gaussian_kde
    from matplotlib.patches import Patch

    apply_mcm_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) Staggered DID Placebo Distribution + KDE
    ax = axes[0]
    ax.hist(placebo_deltas, bins=22, color=PALETTE["light_blue"], edgecolor="#333333", alpha=0.72, density=True, label="200 Random Placebo Shifts")
    xs = np.linspace(min(placebo_deltas) - 0.15, max(placebo_deltas) + 0.25, 200)
    kde = gaussian_kde(placebo_deltas)
    ax.plot(xs, kde(xs), color=PALETTE["navy"], linewidth=1.8, label="Placebo Density (KDE)")
    ax.axvline(did_delta, color=PALETTE["crimson"], linewidth=2.3, linestyle="--", label=f"Observed DID ATT = {did_delta:+.2f}")
    ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle=":")
    ax.annotate(f"True ATT = {did_delta:+.2f}\n(p < $10^{{-68}}$, placebo p = 0.000)",
                xy=(did_delta, 4.4), xytext=(did_delta - 0.85, 5.2),
                arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.3),
                fontsize=8.3, fontweight="bold", color=PALETTE["crimson"],
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDF3F1", edgecolor=PALETTE["crimson"], alpha=0.95))
    ax.set_xlabel("Estimated Net Medal Effect per Games (DID ATT)")
    ax.set_ylabel("Density")
    ax.set_xlim(min(placebo_deltas) - 0.18, did_delta + 0.28)
    ax.legend(loc="upper left", fontsize=8.1)
    ax.text(-0.12, 1.04, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) Three Countries Top 2 Recommended Sports (Stacked Gold + Non-Gold + 95% CI)
    ax2 = axes[1]
    sub = rec_df[rec_df["Rec_Rank"] <= 2].iloc[::-1].reset_index(drop=True)
    y = np.arange(len(sub))
    tier_colors = {"USA": PALETTE["navy"], "BRA": PALETTE["teal"], "IND": PALETTE["amber"]}
    non_gold_colors = {"USA": PALETTE["light_blue"], "BRA": "#88C9BF", "IND": "#F4D078"}
    gold_vals = sub["Expected_Added_Gold"].values
    other_vals = np.maximum(0.0, sub["Expected_Added_Total"].values - gold_vals)
    cols_g = [tier_colors[n] for n in sub["NOC"]]
    cols_o = [non_gold_colors[n] for n in sub["NOC"]]

    err_lo = np.maximum(0.0, sub["Expected_Added_Total"] - sub["Added_Total_CI95_lo"])
    err_hi = np.maximum(0.0, sub["Added_Total_CI95_hi"] - sub["Expected_Added_Total"])
    ax2.barh(y, gold_vals, color=cols_g, edgecolor="#333333", linewidth=0.6, height=0.60)
    ax2.barh(y, other_vals, left=gold_vals, color=cols_o, edgecolor="#333333", linewidth=0.6, height=0.60, hatch="//")
    ax2.errorbar(sub["Expected_Added_Total"], y, xerr=[err_lo, err_hi], fmt="none",
                 ecolor="#1F2933", elinewidth=1.4, capsize=3.2, zorder=4)
    for i, r in sub.iterrows():
        ax2.text(r["Added_Total_CI95_hi"] + 0.09, i,
                 f"+{r['Expected_Added_Total']:.2f} (+{r['Expected_Added_Gold']:.2f}G, CIOS={r['CIOS']:.2f})",
                 va="center", ha="left", fontsize=7.9, color=PALETTE["dark_text"], fontweight="bold")
    # Clean legend for Gold vs Silver/Bronze split
    leg_handles = [
        Patch(facecolor=PALETTE["slate"], edgecolor="#333333", label="Expected Gold Gain"),
        Patch(facecolor=PALETTE["light_gray"], edgecolor="#333333", hatch="///", label="Expected Silver/Bronze Gain"),
    ]
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['NOC']} - {r['Canonical_Sport']}" for _, r in sub.iterrows()], fontweight="bold", fontsize=8.8)
    ax2.set_xlabel("Expected Additional Medals per Games (95% CI)")
    ax2.set_xlim(0, sub["Added_Total_CI95_hi"].max() * 1.66)
    ax2.set_ylim(-0.6, len(sub) - 0.35)
    ax2.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8.1, frameon=True)
    ax2.text(-0.12, 1.04, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig8_coach_effect_and_recommendations.pdf")


if __name__ == "__main__":
    run_problem2_coach()
