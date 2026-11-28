import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from utils import (
    DATA_PROC_DIR,
    DATA_RAW_DIR,
    RESULTS_DIR,
    PALETTE,
    apply_mcm_style,
    ensure_dirs,
    save_fig,
    update_all_results,
)


def two_way_demean(df: pd.DataFrame, cols: list[str], entity_col: str, time_col: str, max_iter: int = 25) -> pd.DataFrame:
    """Alternating projection within-transformation for unbalanced two-way fixed effects."""
    out = df[cols].copy().astype(float)
    for _ in range(max_iter):
        for c in cols:
            out[c] = out[c] - out[c].groupby(df[entity_col]).transform("mean")
            out[c] = out[c] - out[c].groupby(df[time_col]).transform("mean")
    return out


def run_problem1_events() -> dict:
    ensure_dirs()
    panel_csy = pd.read_csv(DATA_PROC_DIR / "panel_country_sport_year.csv")
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    clean_hosts = pd.read_csv(DATA_PROC_DIR / "clean_hosts.csv")

    # 1. Two-way Fixed Effects Regression on Country x Canonical_Sport x Year (1988-2024)
    fe_df = panel_csy[(panel_csy["Year"] >= 1988) & (panel_csy["events_in_prog"] > 0)].copy()
    fe_df = fe_df.merge(panel_cy[["NOC", "Year", "is_special_noc"]], on=["NOC", "Year"], how="left")
    fe_df = fe_df[fe_df["is_special_noc"] == 0].copy()

    fe_df["entity_id"] = fe_df["NOC"] + "_" + fe_df["Canonical_Sport"]
    fe_df["y_log_medals"] = np.log1p(fe_df["sport_medals"])
    fe_df["x_log_events"] = np.log(fe_df["events_in_prog"].clip(lower=1.0))
    fe_df["x_host_curr"] = fe_df["host_curr"].astype(float)
    fe_df["x_host_x_new"] = (fe_df["host_curr"] * fe_df["is_new_sport"]).astype(float)
    fe_df["x_log_athletes"] = np.log1p(fe_df["athletes"])

    reg_cols = ["y_log_medals", "x_log_events", "x_host_curr", "x_host_x_new", "x_log_athletes"]
    dm = two_way_demean(fe_df, reg_cols, "entity_id", "Year")

    X = dm[["x_log_events", "x_host_curr", "x_host_x_new", "x_log_athletes"]]
    y = dm["y_log_medals"]
    ols_fe = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": fe_df["entity_id"]})

    fe_rows = []
    label_map = {
        "x_log_events": "log(Events_in_Sport)",
        "x_host_curr": "Host_Country (General)",
        "x_host_x_new": "Host x Newly_Added_Sport",
        "x_log_athletes": "log(1 + Sport_Athletes)",
    }
    for k in X.columns:
        fe_rows.append({
            "Variable": label_map[k],
            "Coef": float(ols_fe.params[k]),
            "Std_Err": float(ols_fe.bse[k]),
            "t_stat": float(ols_fe.tvalues[k]),
            "p_value": float(ols_fe.pvalues[k]),
        })
    fe_res_df = pd.DataFrame(fe_rows)
    fe_res_df.to_csv(RESULTS_DIR / "p1_event_fe_regression.csv", index=False)

    # 2. Country Sport Importance, RCA & HHI (2012-2024 modern window)
    mod_csy = panel_csy[panel_csy["Year"] >= 2012].merge(
        panel_cy[["NOC", "Year", "is_special_noc"]].drop_duplicates(), on=["NOC", "Year"], how="left"
    )
    mod_csy = mod_csy[mod_csy["is_special_noc"] == 0].copy()

    cs_agg = mod_csy.groupby(["NOC", "Canonical_Sport"], as_index=False).agg(
        medals_12_24=("sport_medals", "sum"),
        gold_12_24=("sport_gold", "sum"),
        athletes_12_24=("athletes", "sum"),
    )
    noc_tot = cs_agg.groupby("NOC")["medals_12_24"].transform("sum")
    sport_tot = cs_agg.groupby("Canonical_Sport")["medals_12_24"].transform("sum")
    global_tot = cs_agg["medals_12_24"].sum()

    cs_agg["share_within_noc"] = np.where(noc_tot > 0, cs_agg["medals_12_24"] / noc_tot, 0.0)
    world_sport_share = np.where(global_tot > 0, sport_tot / global_tot, 0.0)
    cs_agg["RCA"] = np.where(world_sport_share > 0, cs_agg["share_within_noc"] / world_sport_share, 0.0)
    cs_agg.to_csv(RESULTS_DIR / "p1_country_sport_rca.csv", index=False)

    # Verify sum_s w_{c,s} == 1 for medal-winning NOCs
    chk = cs_agg.groupby("NOC")["share_within_noc"].sum()
    assert np.allclose(chk[chk > 0], 1.0, atol=1e-6)

    # 3. Host Lifecycle (1988-2024) + Newly Added Sports Empirical Attribution
    cy_sov = panel_cy[panel_cy["is_special_noc"] == 0].copy()
    hosts_modern = clean_hosts[(clean_hosts["Year"] >= 1988) & (clean_hosts["Year"] <= 2024)].copy()
    hl_rows = []
    for _, hr in hosts_modern.iterrows():
        yr = int(hr["Year"])
        noc = hr["Host_NOC"]
        prev = cy_sov[(cy_sov["NOC"] == noc) & (cy_sov["Year"] == yr - 4)]
        curr = cy_sov[(cy_sov["NOC"] == noc) & (cy_sov["Year"] == yr)]
        nxt = cy_sov[(cy_sov["NOC"] == noc) & (cy_sov["Year"] == yr + 4)]
        g_p = int(prev["Gold"].sum())
        t_p = int(prev["Total"].sum())
        g_c = int(curr["Gold"].sum())
        t_c = int(curr["Total"].sum())
        g_n = float(nxt["Gold"].sum()) if yr < 2024 else np.nan
        t_n = float(nxt["Total"].sum()) if yr < 2024 else np.nan
        hl_rows.append({
            "Year": yr, "Host_NOC": noc, "City": hr["City"],
            "Gold_prev": g_p, "Gold_host": g_c, "Gold_next": g_n,
            "Total_prev": t_p, "Total_host": t_c, "Total_next": t_n,
            "Gold_Lift": g_c - g_p, "Total_Lift": t_c - t_p,
            "Gold_Drop": (g_n - g_c) if np.isfinite(g_n) else np.nan,
            "Total_Drop": (t_n - t_c) if np.isfinite(t_n) else np.nan,
        })
    hl_df = pd.DataFrame(hl_rows)
    hl_df.to_csv(RESULTS_DIR / "p1_host_lifecycle.csv", index=False)

    # Empirical check on newly added sports in 2020 (JPN) & 2024 (FRA)
    ath = pd.read_csv(DATA_RAW_DIR / "summerOly_athletes.csv")
    jpn20_new = ath[(ath["Year"] == 2020) & (ath["NOC"] == "JPN") & (ath["Sport"].isin(["Baseball/Softball", "Karate"])) & (ath["Medal"] != "No medal")].drop_duplicates(subset=["Event", "Medal"])
    fra24_new = ath[(ath["Year"] == 2024) & (ath["NOC"] == "FRA") & (ath["Sport"] == "Breaking") & (ath["Medal"] != "No medal")].drop_duplicates(subset=["Event", "Medal"])

    plot_fig5_rca_heatmap(cs_agg)
    plot_fig6_host_lifecycle(hl_df, len(jpn20_new), int((jpn20_new["Medal"] == "Gold").sum()), len(fra24_new))

    payload = {
        "fe_within_r2": float(ols_fe.rsquared),
        "fe_n_obs": int(ols_fe.nobs),
        "fe_coefficients": fe_rows,
        "host_mean_gold_lift": float(hl_df["Gold_Lift"].mean()),
        "host_mean_total_lift": float(hl_df["Total_Lift"].mean()),
        "host_mean_gold_drop": float(hl_df["Gold_Drop"].mean()),
        "host_mean_total_drop": float(hl_df["Total_Drop"].mean()),
        "tokyo2020_jpn_new_sport_medals": int(len(jpn20_new)),
        "tokyo2020_jpn_new_sport_gold": int((jpn20_new["Medal"] == "Gold").sum()),
        "paris2024_fra_new_sport_medals": int(len(fra24_new)),
    }
    update_all_results("problem1_events", payload)
    print("PROBLEM 1C COMPLETED. FE Within R2:", round(ols_fe.rsquared, 4))
    print(fe_res_df.to_string(index=False))
    return payload


def plot_fig5_rca_heatmap(cs_agg: pd.DataFrame) -> None:
    apply_mcm_style()
    top_nocs = ["USA", "CHN", "GBR", "JPN", "AUS", "FRA", "GER", "ITA", "NED", "KOR"]
    top_sports = (
        cs_agg.groupby("Canonical_Sport")["medals_12_24"]
        .sum()
        .sort_values(ascending=False)
        .head(12)
        .index.tolist()
    )
    sub = cs_agg[cs_agg["NOC"].isin(top_nocs) & cs_agg["Canonical_Sport"].isin(top_sports)].copy()
    piv_rca = sub.pivot(index="NOC", columns="Canonical_Sport", values="RCA").reindex(index=top_nocs, columns=top_sports).fillna(0.0)
    piv_sh = sub.pivot(index="NOC", columns="Canonical_Sport", values="share_within_noc").reindex(index=top_nocs, columns=top_sports).fillna(0.0)

    log_rca = np.log2(piv_rca + 0.25)
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    im = ax.imshow(log_rca.values, cmap="YlGnBu", aspect="auto", vmin=-2.0, vmax=2.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"$\log_2(\mathrm{RCA} + 0.25)$", fontsize=9.8)

    for i in range(len(top_nocs)):
        for j in range(len(top_sports)):
            rca_v = piv_rca.iloc[i, j]
            sh_v = piv_sh.iloc[i, j]
            val_c = log_rca.iloc[i, j]
            txt_col = "white" if val_c > 0.9 else "#1F2933"
            txt = f"{rca_v:.1f}\n({sh_v:.0%})" if sh_v >= 0.01 else "-"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.3, color=txt_col, fontweight="bold" if rca_v >= 1.5 else "normal")

    ax.set_xticks(np.arange(len(top_sports)))
    ax.set_xticklabels(top_sports, rotation=32, ha="right", fontsize=9.2)
    ax.set_yticks(np.arange(len(top_nocs)))
    ax.set_yticklabels(top_nocs, fontweight="bold", fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, len(top_sports), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(top_nocs), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "fig5_sport_importance_rca.pdf")


def plot_fig6_host_lifecycle(hl_df: pd.DataFrame, jpn_new: int, jpn_new_g: int, fra_new: int) -> None:
    apply_mcm_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # (a) Host 3-stage trajectory
    ax = axes[0]
    sub = hl_df.dropna(subset=["Total_next"]).copy()
    stages = ["t - 4 (Pre-Host)", "t (Host Year)", "t + 4 (Post-Host)"]
    x = np.array([0, 1, 2])
    for _, r in sub.iterrows():
        vals = [r["Total_prev"], r["Total_host"], r["Total_next"]]
        ax.plot(x, vals, marker="o", alpha=0.50, linewidth=1.25, markersize=4.0, label=f"{r['Host_NOC']} {r['Year']}")
    mean_vals = [sub["Total_prev"].mean(), sub["Total_host"].mean(), sub["Total_next"].mean()]
    ax.plot(x, mean_vals, marker="s", color=PALETTE["crimson"], linewidth=2.9, markersize=7.8, zorder=5, label="Mean Trajectory")
    offsets_y = [6.5, 7.5, 6.5]
    for xi, mv, dy in zip(x, mean_vals, offsets_y):
        ax.text(xi, mv + dy, f"Mean: {mv:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                color=PALETTE["crimson"], zorder=6,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["crimson"], alpha=0.92, lw=0.8))
    ax.annotate("+14.6 Lift", xy=(0.55, 47.0), xytext=(0.18, 66.0),
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
                fontsize=8.3, fontweight="bold", color=PALETTE["teal"],
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F0F9F7", edgecolor=PALETTE["teal"], lw=0.7))
    ax.annotate("−6.1 Drop", xy=(1.55, 49.0), xytext=(1.35, 31.0),
                arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=1.2),
                fontsize=8.3, fontweight="bold", color=PALETTE["slate"],
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F5F7FA", edgecolor=PALETTE["slate"], lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontweight="bold")
    ax.set_ylabel("Total Medals Won by Host NOC")
    ax.set_ylim(-2, 114)
    ax.legend(ncol=2, fontsize=7.5, loc="upper right")
    ax.text(-0.12, 1.04, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) Decomposition of Host Lift vs Host-Added Sports
    ax2 = axes[1]
    labels = ["Tokyo 2020 (JPN)\nTotal Lift = +17", "Tokyo 2020 (JPN)\nGold Lift = +15", "Paris 2024 (FRA)\nTotal Lift = +31"]
    added_sport = [jpn_new, jpn_new_g, fra_new]
    general_lift = [17 - jpn_new, 15 - jpn_new_g, 31 - fra_new]
    x2 = np.arange(len(labels))
    ax2.bar(x2, general_lift, width=0.5, color=PALETTE["navy"], edgecolor="#333333", label="Core Program Host Effect")
    ax2.bar(x2, added_sport, bottom=general_lift, width=0.5, color=PALETTE["amber"], edgecolor="#333333", label="Host-Selected New Sports")
    for i in range(len(labels)):
        ax2.text(x2[i], general_lift[i] / 2, f"{general_lift[i]}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
        ax2.text(x2[i], general_lift[i] + added_sport[i] + 0.7, f"+{added_sport[i]} new", ha="center", va="bottom", color=PALETTE["dark_text"], fontweight="bold", fontsize=8.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("Medal Gain vs. Previous Games (t - 4)")
    ax2.set_ylim(0, 38)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.text(-0.12, 1.04, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig6_host_effect_decomposition.pdf")


if __name__ == "__main__":
    run_problem1_events()
