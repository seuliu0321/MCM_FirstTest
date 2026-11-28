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

    # 4. 4x4 Joint Sensitivity Grid (Decay_Gamma x Train_Window) for 2D Response Surface
    grid_rows = []
    start_years = [1960, 1984, 1988, 1992]
    for sy in start_years:
        for g in gammas:
            res = run_problem1_medals(gamma=g, start_year=sy, save_outputs=False)
            p_df = res["proj_df"].set_index("NOC")
            grid_rows.append({
                "start_year": sy,
                "gamma": g,
                "Gold_OOF_RMSE": round(res["gold_ens"]["RMSE"], 4),
                "Total_OOF_RMSE": round(res["total_ens"]["RMSE"], 4),
                "Total_PICP_2024": round(res["total_ens"]["PICP_2024"], 4),
                "USA_2028_Total": float(p_df.loc["USA", "Total_2028_pred"]),
            })
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(RESULTS_DIR / "sensitivity_2d_grid.csv", index=False)

    plot_fig10_sensitivity(grid_df, scen_df, coach_sens_df)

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


def plot_fig10_sensitivity(grid_df: pd.DataFrame, scen_df: pd.DataFrame, coach_sens_df: pd.DataFrame) -> None:
    from scipy.ndimage import zoom
    from matplotlib.patches import Rectangle

    apply_mcm_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6))

    # (a) 2D Continuous Joint Parameter Sensitivity Surface (Decay gamma x Train Window)
    ax = axes[0, 0]
    piv = grid_df.pivot(index="start_year", columns="gamma", values="Total_OOF_RMSE")
    piv_usa = grid_df.pivot(index="start_year", columns="gamma", values="USA_2028_Total")
    z_mat = piv.values
    z_smooth = zoom(z_mat, 16, order=3)
    im = ax.imshow(
        z_smooth, cmap="YlGnBu_r", aspect="auto", origin="lower",
        extent=[-0.5, len(piv.columns) - 0.5, -0.5, len(piv.index) - 0.5],
        vmin=z_mat.min() - 0.03, vmax=z_mat.max() + 0.03,
    )
    xs_s = np.linspace(-0.5, len(piv.columns) - 0.5, z_smooth.shape[1])
    ys_s = np.linspace(-0.5, len(piv.index) - 0.5, z_smooth.shape[0])
    cs = ax.contour(xs_s, ys_s, z_smooth, levels=6, colors="#1F2933", linewidths=0.7, alpha=0.55)
    ax.clabel(cs, inline=True, fontsize=7.0, fmt="%.2f")

    for i, sy in enumerate(piv.index):
        for j, g in enumerate(piv.columns):
            val = z_mat[i, j]
            usa_v = piv_usa.values[i, j]
            is_base = (sy == 1988 and abs(g - 0.65) < 1e-6)
            tcol = "white" if val < 2.84 else "#1F2933"
            ax.text(j, i, f"{val:.2f}\n({usa_v:.0f})", ha="center", va="center",
                    fontsize=7.6, fontweight="bold" if is_base else "normal", color=tcol, zorder=6)
            if is_base:
                ax.add_patch(Rectangle((j - 0.44, i - 0.40), 0.88, 0.80,
                                       facecolor="none", edgecolor=PALETTE["amber"], linewidth=2.3, zorder=5))

    cbar = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.03)
    cbar.set_label("Total OOF RMSE", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels([rf"$\gamma={g:.2f}$" for g in piv.columns], fontsize=8.6)
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels([f"{sy}–24" for sy in piv.index], fontsize=8.6, fontweight="bold")
    ax.set_xlabel("Temporal Decay Parameter")
    ax.set_ylabel("Training Window")
    ax.set_title("Joint RMSE Surface (USA 2028 Total)", fontsize=9.5, fontweight="bold", pad=6)
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.14, 1.05, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) 5-Group Feature Ablation & Closed-Loop Coach Feedback (Delta RMSE)
    ax_abl = axes[0, 1]
    abl_path = RESULTS_DIR / "p5_ablation_study.csv"
    cl_path = RESULTS_DIR / "p1_closed_loop_ablation.csv"
    if abl_path.exists() and cl_path.exists():
        abl_df = pd.read_csv(abl_path)
        cl_df = pd.read_csv(cl_path)
        cl_row = cl_df[cl_df["Setting"].str.contains("Closed-Loop")].iloc[0]
        combined = pd.concat([
            pd.DataFrame([{"Label": "+ Lagged Coach Shock\n(Closed-Loop)", "Delta_RMSE": float(cl_row["Delta_RMSE"])}]),
            abl_df.rename(columns={"Ablation": "Label"})[["Label", "Delta_RMSE"]].iloc[::-1],
        ], ignore_index=True)
        y_abl = np.arange(len(combined))
        cols_abl = [PALETTE["teal"] if d < 0 else PALETTE["crimson"] for d in combined["Delta_RMSE"]]
        ax_abl.axvline(0, color="#333333", linewidth=1.1)
        ax_abl.barh(y_abl, combined["Delta_RMSE"], height=0.58, color=cols_abl, edgecolor="#333333", linewidth=0.6, alpha=0.88)
        for i, r in combined.iterrows():
            d = r["Delta_RMSE"]
            ha = "right" if d < 0 else "left"
            off = -0.012 if d < 0 else 0.012
            ax_abl.text(d + off, i, f"{d:+.3f}", va="center", ha=ha, fontsize=8.2, fontweight="bold",
                        color=PALETTE["teal"] if d < 0 else PALETTE["crimson"])
        ax_abl.set_yticks(y_abl)
        ax_abl.set_yticklabels(combined["Label"], fontsize=8.4, fontweight="bold")
        ax_abl.set_xlabel(r"Change in Total OOF RMSE ($\Delta$RMSE vs. Baseline 2.816)")
        ax_abl.set_xlim(-0.18, combined["Delta_RMSE"].max() + 0.11)
        ax_abl.set_title("Feature Ablation & Closed-Loop Coach Gain", fontsize=9.5, fontweight="bold", pad=6)
    ax_abl.text(-0.14, 1.05, "(b)", transform=ax_abl.transAxes, fontsize=11.5, fontweight="bold")

    # (c) 2028 Scenario Comparison for Top 6 NOCs
    ax2 = axes[1, 0]
    top6 = scen_df.head(6)
    x = np.arange(len(top6))
    w = 0.26
    ax2.bar(x - w, top6["Baseline_329"], width=w, color=PALETTE["navy"], edgecolor="#333333", linewidth=0.4, label="Baseline (329)")
    ax2.bar(x, top6["LA28_Expansion_347"], width=w, color=PALETTE["teal"], edgecolor="#333333", linewidth=0.4, label="LA28 +18 Events")
    ax2.bar(x + w, top6["RUS_Return_Scenario"], width=w, color=PALETTE["crimson"], edgecolor="#333333", linewidth=0.4, label="RUS/ROC Return")
    usa_r = top6[top6["NOC"] == "USA"].iloc[0]
    ax2.text(0, usa_r["LA28_Expansion_347"] + 2.5, f"+{usa_r['LA28_Expansion_347'] - usa_r['Baseline_329']:.1f}",
             ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["teal"])
    ax2.text(0 + w + 0.05, usa_r["RUS_Return_Scenario"] + 2.5, f"{usa_r['RUS_Return_Scenario'] - usa_r['Baseline_329']:.1f}",
             ha="left", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["crimson"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(top6["NOC"], fontweight="bold")
    ax2.set_ylabel("Projected 2028 Total Medals")
    ax2.set_ylim(0, top6["LA28_Expansion_347"].max() * 1.15)
    ax2.set_title("2028 Programme & Geopolitical Scenarios", fontsize=9.5, fontweight="bold", pad=6)
    ax2.legend(loc="upper right", fontsize=8.0)
    ax2.text(-0.14, 1.05, "(c)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    # (d) Great Coach Z-threshold ATT Stability with 95% CI Ribbon
    ax3 = axes[1, 1]
    xc = np.arange(len(coach_sens_df))
    y_att = coach_sens_df["DID_Total_ATT"].values
    y_err = 1.96 * coach_sens_df["Std_Err"].values
    ax3.fill_between(xc, y_att - y_err, y_att + y_err, color=PALETTE["light_blue"], alpha=0.28, label="95% CI Band")
    ax3.errorbar(xc, y_att, yerr=y_err, fmt="D-", color=PALETTE["navy"], ecolor=PALETTE["crimson"],
                 elinewidth=2.0, capsize=4.5, markersize=6.5, label="DID Estimate")
    for i, r in coach_sens_df.iterrows():
        ax3.text(i, r["DID_Total_ATT"] + 1.96 * r["Std_Err"] + 0.08, f"n={int(r['N_Events'])}\n+{r['DID_Total_ATT']:.2f}",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([rf"$Z \geq {z:.1f}$" for z in coach_sens_df["Z_Threshold"]], fontweight="bold")
    ax3.set_xlabel("Breakpoint Detection Threshold")
    ax3.set_ylabel("Estimated Coach ATT (Medals/Games)")
    ax3.set_xlim(-0.3, 2.3)
    ax3.set_ylim(0, max(y_att + y_err) * 1.26)
    ax3.set_title("Coach Breakpoint Threshold Stability", fontsize=9.5, fontweight="bold", pad=6)
    ax3.legend(loc="lower right", fontsize=8.0)
    ax3.text(-0.14, 1.05, "(d)", transform=ax3.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig10_sensitivity_analysis.pdf")


if __name__ == "__main__":
    run_sensitivity_suite()
