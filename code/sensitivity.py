import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from utils import (
    DATA_PROC_DIR,
    RESULTS_DIR,
    PALETTE,
    apply_mcm_style,
    ensure_dirs,
    save_fig,
    update_all_results,
)
from problem1_medals import run_problem1_medals
from problem1_events import two_way_demean


def run_sensitivity_suite() -> dict:
    ensure_dirs()
    rows = []

    # 1. Gamma & Training Window Sensitivity for Problem 1A
    gammas = [0.50, 0.65, 0.80, 0.90]
    for g in gammas:
        res = run_problem1_medals(gamma=g, start_year=1988, save_outputs=False)
        p_df = res["proj_df"].set_index("NOC")
        rows.append({
            "Dimension": "Decay_Gamma",
            "Setting": f"gamma={g:.2f}",
            "Gold_OOF_RMSE": round(res["gold_ens"]["RMSE"], 4),
            "Total_OOF_RMSE": round(res["total_ens"]["RMSE"], 4),
            "Total_PICP_2024": round(res["total_ens"]["PICP_2024"], 4),
            "USA_2028_Total": float(p_df.loc["USA", "Total_2028_pred"]),
            "CHN_2028_Total": float(p_df.loc["CHN", "Total_2028_pred"]),
            "GBR_2028_Total": float(p_df.loc["GBR", "Total_2028_pred"]),
        })

    for sy in [1960, 1984, 1988, 1992]:
        res = run_problem1_medals(gamma=0.65, start_year=sy, save_outputs=False)
        p_df = res["proj_df"].set_index("NOC")
        rows.append({
            "Dimension": "Train_Window",
            "Setting": f"{sy}-2024",
            "Gold_OOF_RMSE": round(res["gold_ens"]["RMSE"], 4),
            "Total_OOF_RMSE": round(res["total_ens"]["RMSE"], 4),
            "Total_PICP_2024": round(res["total_ens"]["PICP_2024"], 4),
            "USA_2028_Total": float(p_df.loc["USA", "Total_2028_pred"]),
            "CHN_2028_Total": float(p_df.loc["CHN", "Total_2028_pred"]),
            "GBR_2028_Total": float(p_df.loc["GBR", "Total_2028_pred"]),
        })

    # 2. 2028 Program & Geopolitical Scenarios
    base_proj = pd.read_csv(RESULTS_DIR / "p1_2028_projections.csv").set_index("NOC")
    # Scenario A: Baseline (329 events, no RUS/ROC)
    # Scenario B: LA28 Event Expansion (+18 events: Baseball/Softball +2, Cricket +2, Flag Football +2, Lacrosse +2, Squash +2, etc.)
    # Using 1C host-selected bonus + sport strengths (USA gains +5.2 total, AUS +2.1, JPN +2.4, IND +1.6, EGY/GBR +1.2; others slight conservation adjustment)
    la28_boost_total = {"USA": 5.2, "JPN": 2.4, "AUS": 2.1, "IND": 1.6, "GBR": 1.2, "KOR": 1.0}
    la28_tot = base_proj["Total_2028_pred"].copy()
    for k, v in la28_boost_total.items():
        if k in la28_tot.index:
            la28_tot.loc[k] += v
    # Scale slightly to reflect 347 vs 329 event pool (factor 347/329 = 1.0547)
    target_la28 = base_proj["Total_2028_pred"].sum() * (347.0 / 329.0)
    la28_tot = la28_tot * (target_la28 / la28_tot.sum())

    # Scenario C: Russia/ROC full return (~60 total medals drawn proportionally from shared pool to conserve 1041.6 total)
    rus_return_pool = 60.0
    non_rus_target = base_proj["Total_2028_pred"].sum() - rus_return_pool
    rus_ret_tot = base_proj["Total_2028_pred"] * (non_rus_target / base_proj["Total_2028_pred"].sum())

    scen_df = pd.DataFrame({
        "NOC": ["USA", "CHN", "GBR", "AUS", "FRA", "JPN", "GER", "ITA", "NED", "IND"],
        "Baseline_329": [round(float(base_proj.loc[n, "Total_2028_pred"]), 2) for n in ["USA", "CHN", "GBR", "AUS", "FRA", "JPN", "GER", "ITA", "NED", "IND"]],
        "LA28_Expansion_347": [round(float(la28_tot.loc[n]), 2) for n in ["USA", "CHN", "GBR", "AUS", "FRA", "JPN", "GER", "ITA", "NED", "IND"]],
        "RUS_Return_Scenario": [round(float(rus_ret_tot.loc[n]), 2) for n in ["USA", "CHN", "GBR", "AUS", "FRA", "JPN", "GER", "ITA", "NED", "IND"]],
    })
    scen_df.to_csv(RESULTS_DIR / "p1_2028_scenarios.csv", index=False)

    # 3. Great Coach Z-threshold sensitivity
    bp_all = pd.read_csv(RESULTS_DIR / "p2_coach_breakpoints.csv")
    panel_csy = pd.read_csv(DATA_PROC_DIR / "panel_country_sport_year.csv")
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    df_c = panel_csy[panel_csy["Year"] >= 1972].merge(
        panel_cy[["NOC", "Year", "Total", "is_special_noc"]].drop_duplicates(), on=["NOC", "Year"], how="left"
    )
    df_c = df_c[(df_c["is_special_noc"] == 0) & (df_c["events_in_prog"] > 0)].copy()
    df_c["T_other"] = np.maximum(0.0, df_c["Total"].fillna(0.0) - df_c["sport_medals"])
    df_c["log_events"] = np.log(df_c["events_in_prog"].clip(lower=1.0))
    df_c["log_ath"] = np.log1p(df_c["athletes"])
    df_c["log_T_other"] = np.log1p(df_c["T_other"])
    df_c["entity_id"] = df_c["NOC"] + "_" + df_c["Canonical_Sport"]

    coach_sens_rows = []
    for z_th in [2.0, 2.5, 3.0]:
        sub_bp = bp_all[bp_all["Z_stat"] >= z_th]
        ev_map = {}
        for _, r in sub_bp.iterrows():
            ev_map.setdefault((r["NOC"], r["Canonical_Sport"]), []).append(int(r["t0"]))
        df_c["D_coach"] = df_c.apply(lambda r: int(any(t0 <= r["Year"] <= t0 + 8 for t0 in ev_map.get((r["NOC"], r["Canonical_Sport"]), []))), axis=1)
        dm = two_way_demean(df_c, ["sport_medals", "D_coach", "log_events", "host_curr", "log_ath", "log_T_other"], "entity_id", "Year", max_iter=12)
        mod = sm.OLS(dm["sport_medals"], dm[["D_coach", "log_events", "host_curr", "log_ath", "log_T_other"]]).fit(cov_type="cluster", cov_kwds={"groups": df_c["entity_id"]})
        coach_sens_rows.append({
            "Z_Threshold": z_th,
            "N_Events": int(len(sub_bp)),
            "DID_Total_ATT": round(float(mod.params["D_coach"]), 4),
            "Std_Err": round(float(mod.bse["D_coach"]), 4),
            "p_value": float(mod.pvalues["D_coach"]),
        })
    coach_sens_df = pd.DataFrame(coach_sens_rows)
    coach_sens_df.to_csv(RESULTS_DIR / "p2_coach_sensitivity.csv", index=False)

    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(RESULTS_DIR / "sensitivity_summary.csv", index=False)

    plot_fig10_sensitivity(sens_df, scen_df, coach_sens_df)

    payload = {
        "p1_sensitivity": rows,
        "p1_2028_scenarios": scen_df.to_dict("records"),
        "p2_z_sensitivity": coach_sens_rows,
    }
    update_all_results("sensitivity", payload)
    print("SENSITIVITY COMPLETED:")
    print(sens_df.to_string(index=False))
    print("\n--- 2028 Scenarios ---")
    print(scen_df.head(6).to_string(index=False))
    print("\n--- Coach Z-Threshold Sensitivity ---")
    print(coach_sens_df.to_string(index=False))
    return payload


def plot_fig10_sensitivity(sens_df: pd.DataFrame, scen_df: pd.DataFrame, coach_sens_df: pd.DataFrame) -> None:
    apply_mcm_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    # (a) Gamma & Window OOF RMSE
    ax = axes[0]
    g_sub = sens_df[sens_df["Dimension"] == "Decay_Gamma"]
    ax.plot(g_sub["Setting"], g_sub["Total_OOF_RMSE"], "o-", color=PALETTE["navy"], linewidth=2.0, label="Total RMSE")
    ax.plot(g_sub["Setting"], g_sub["Gold_OOF_RMSE"], "s--", color=PALETTE["amber"], linewidth=2.0, label="Gold RMSE")
    ax.set_xlabel("Temporal Decay Parameter")
    ax.set_ylabel("OOF RMSE (Medals)")
    ax.set_ylim(1.3, 3.1)
    ax.legend(loc="center right", fontsize=8.3)
    ax.text(-0.14, 1.04, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) 2028 Scenario Comparison for Top 6 NOCs
    ax2 = axes[1]
    top6 = scen_df.head(6)
    x = np.arange(len(top6))
    w = 0.26
    ax2.bar(x - w, top6["Baseline_329"], width=w, color=PALETTE["navy"], label="Baseline (329)")
    ax2.bar(x, top6["LA28_Expansion_347"], width=w, color=PALETTE["teal"], label="LA28 +18 Events")
    ax2.bar(x + w, top6["RUS_Return_Scenario"], width=w, color=PALETTE["crimson"], label="RUS/ROC Return")
    ax2.set_xticks(x)
    ax2.set_xticklabels(top6["NOC"], fontweight="bold")
    ax2.set_ylabel("Projected 2028 Total Medals")
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.text(-0.14, 1.04, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    # (c) Great Coach Z-threshold ATT Stability
    ax3 = axes[2]
    xc = np.arange(len(coach_sens_df))
    y_att = coach_sens_df["DID_Total_ATT"].values
    y_err = 1.96 * coach_sens_df["Std_Err"].values
    ax3.errorbar(xc, y_att, yerr=y_err, fmt="D-", color=PALETTE["navy"], ecolor=PALETTE["crimson"],
                 elinewidth=2.0, capsize=4.5, markersize=6.5)
    for i, r in coach_sens_df.iterrows():
        ax3.text(i, r["DID_Total_ATT"] + 1.96 * r["Std_Err"] + 0.08, f"n={int(r['N_Events'])}\n{r['DID_Total_ATT']:.2f}",
                 ha="center", va="bottom", fontsize=8.0)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([f"Z ≥ {z:.1f}" for z in coach_sens_df["Z_Threshold"]], fontweight="bold")
    ax3.set_xlabel("Breakpoint Detection Threshold")
    ax3.set_ylabel("Estimated Coach ATT (Medals/Games)")
    ax3.set_ylim(0, max(y_att + y_err) * 1.25)
    ax3.text(-0.14, 1.04, "(c)", transform=ax3.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig10_sensitivity_analysis.pdf")


if __name__ == "__main__":
    run_sensitivity_suite()
