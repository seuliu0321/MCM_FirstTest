import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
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


def run_problem3_insights() -> dict:
    ensure_dirs()
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    panel_csy = pd.read_csv(DATA_PROC_DIR / "panel_country_sport_year.csv")
    clean_prog = pd.read_csv(DATA_PROC_DIR / "clean_programs.csv")
    hl_df = pd.read_csv(RESULTS_DIR / "p1_host_lifecycle.csv")
    rca_df = pd.read_csv(RESULTS_DIR / "p1_country_sport_rca.csv")

    # 1. Insight 1: Medal Concentration (HHI) vs Program Volatility Vulnerability (V_c)
    prog_2000 = clean_prog[clean_prog["Year"] >= 2000].copy()
    sport_cv = (
        prog_2000.groupby("Canonical_Sport")["events_in_prog"]
        .agg(lambda s: float(np.std(s) / max(np.mean(s), 1.0)))
        .to_dict()
    )
    rca_df["sport_cv"] = rca_df["Canonical_Sport"].map(sport_cv).fillna(0.0)
    rca_df["hhi_term"] = rca_df["share_within_noc"] ** 2
    rca_df["vuln_term"] = rca_df["share_within_noc"] * rca_df["sport_cv"]

    noc_tot = rca_df.groupby("NOC", as_index=False).agg(
        medals_12_24=("medals_12_24", "sum"),
        HHI=("hhi_term", "sum"),
        Vulnerability=("vuln_term", "sum"),
        n_medal_sports=("medals_12_24", lambda s: int((s > 0).sum())),
    )
    top35 = noc_tot[noc_tot["medals_12_24"] >= 15].sort_values("medals_12_24", ascending=False).head(35).copy().reset_index(drop=True)
    hhi_med = float(top35["HHI"].median())
    vuln_med = float(top35["Vulnerability"].median())

    def quadrant(r):
        if r["HHI"] <= hhi_med and r["Vulnerability"] <= vuln_med:
            return "Diversified & Resilient"
        if r["HHI"] > hhi_med and r["Vulnerability"] > vuln_med:
            return "Concentrated & Vulnerable"
        if r["HHI"] > hhi_med:
            return "Specialized & Stable"
        return "Broad & Program-Exposed"

    top35["Quadrant"] = top35.apply(quadrant, axis=1)
    top35.to_csv(RESULTS_DIR / "p3_hhi_vulnerability.csv", index=False)

    # 2. Insight 2: Host Legacy Retention Rate (LRR)
    hl_comp = hl_df.dropna(subset=["Total_next"]).copy()
    hl_comp["LRR"] = np.where(
        np.abs(hl_comp["Total_host"] - hl_comp["Total_prev"]) > 0,
        (hl_comp["Total_next"] - hl_comp["Total_prev"]) / (hl_comp["Total_host"] - hl_comp["Total_prev"]),
        np.nan,
    )
    hl_comp.to_csv(RESULTS_DIR / "p3_host_lrr.csv", index=False)
    pos_lift = hl_comp[hl_comp["Total_Lift"] > 0]
    mean_lrr = float(pos_lift["LRR"].mean())
    median_lrr = float(pos_lift["LRR"].median())

    # 3. Insight 3: Gender Equity & Female Medal Efficiency (FME)
    ath_cy = panel_cy[(panel_cy["Year"] >= 1988) & (panel_cy["is_special_noc"] == 0)].copy()
    global_fem = ath_cy.groupby("Year", as_index=False).agg(
        total_entries=("entries", "sum"),
        female_entries=("female_entries", "sum"),
    )
    global_fem["global_female_share"] = global_fem["female_entries"] / global_fem["total_entries"]

    # Female vs Male medal conversion efficiency from panel_sport_sex_year (2012-2024)
    panel_ssy = pd.read_csv(DATA_PROC_DIR / "panel_sport_sex_year.csv")
    ssy_mod = panel_ssy[panel_ssy["Year"] >= 2012].merge(
        panel_cy[["NOC", "Year", "is_special_noc"]].drop_duplicates(), on=["NOC", "Year"], how="left"
    )
    ssy_mod = ssy_mod[ssy_mod["is_special_noc"] == 0]
    sex_agg = ssy_mod.groupby(["NOC", "Sex"], as_index=False).agg(
        athletes=("athletes", "sum"),
        medals=("medals", "sum"),
    )
    piv_a = sex_agg.pivot(index="NOC", columns="Sex", values="athletes").fillna(0.0)
    piv_m = sex_agg.pivot(index="NOC", columns="Sex", values="medals").fillna(0.0)

    fem_df = pd.DataFrame(index=piv_a.index)
    fem_df["ath_F"] = piv_a.get("F", 0.0)
    fem_df["ath_M"] = piv_a.get("M", 0.0)
    fem_df["med_F"] = piv_m.get("F", 0.0)
    fem_df["med_M"] = piv_m.get("M", 0.0)
    fem_df["total_med"] = fem_df["med_F"] + fem_df["med_M"]
    fem_df["rate_F"] = fem_df["med_F"] / np.maximum(fem_df["ath_F"], 1.0)
    fem_df["rate_M"] = fem_df["med_M"] / np.maximum(fem_df["ath_M"], 1.0)
    fem_df["FME"] = (fem_df["rate_F"] + 0.01) / (fem_df["rate_M"] + 0.01)
    fem_df["female_medal_share"] = fem_df["med_F"] / np.maximum(fem_df["total_med"], 1.0)

    # Compare recent medal growth (2024 vs 2012) among active 2024 NOCs (exclude RUS which was banned in 2024)
    cy_12 = panel_cy[(panel_cy["Year"] == 2012) & (panel_cy["is_special_noc"] == 0)].set_index("NOC")["Total"]
    cy_24 = panel_cy[(panel_cy["Year"] == 2024) & (panel_cy["is_special_noc"] == 0)].set_index("NOC")["Total"]
    fem_df["Total_2012"] = fem_df.index.map(cy_12).fillna(0.0)
    fem_df["Total_2024"] = fem_df.index.map(cy_24).fillna(0.0)
    fem_df["Growth_24_vs_12"] = fem_df["Total_2024"] - fem_df["Total_2012"]
    fem_sub = fem_df[
        (fem_df["total_med"] >= 10)
        & (fem_df["ath_F"] >= 20)
        & (fem_df["ath_M"] >= 20)
        & (fem_df["Total_2024"] > 0)
    ].copy().reset_index()

    rho_fme, p_fme = spearmanr(fem_sub["female_medal_share"], fem_sub["Growth_24_vs_12"])
    hi_fme = fem_sub[fem_sub["FME"] >= 1.0]["Growth_24_vs_12"]
    lo_fme = fem_sub[fem_sub["FME"] < 1.0]["Growth_24_vs_12"]
    u_stat, p_u = mannwhitneyu(hi_fme, lo_fme, alternative="greater")

    fem_sub.to_csv(RESULTS_DIR / "p3_gender_efficiency.csv", index=False)

    plot_fig9_strategic_insights(top35, hhi_med, vuln_med, global_fem, fem_sub, rho_fme, p_fme)

    payload = {
        "hhi_median_top35": hhi_med,
        "vuln_median_top35": vuln_med,
        "quadrant_counts": top35["Quadrant"].value_counts().to_dict(),
        "top35_examples": top35[top35["NOC"].isin(["USA", "CHN", "GBR", "FRA", "KEN", "JAM", "KOR", "JPN"])][
            ["NOC", "medals_12_24", "HHI", "Vulnerability", "Quadrant"]
        ].to_dict("records"),
        "host_mean_lrr": mean_lrr,
        "host_median_lrr": median_lrr,
        "host_lrr_table": hl_comp[["Year", "Host_NOC", "Total_Lift", "Total_next", "LRR"]].to_dict("records"),
        "global_female_share_1988": float(global_fem[global_fem["Year"] == 1988]["global_female_share"].iloc[0]),
        "global_female_share_2024": float(global_fem[global_fem["Year"] == 2024]["global_female_share"].iloc[0]),
        "female_share_vs_growth_spearman_r": float(rho_fme),
        "female_share_vs_growth_p": float(p_fme),
        "fme_ge1_mean_growth": float(hi_fme.mean()),
        "fme_lt1_mean_growth": float(lo_fme.mean()),
        "fme_mannwhitney_p": float(p_u),
    }
    update_all_results("problem3_insights", payload)
    print(f"PROBLEM 3 COMPLETED: Mean LRR={mean_lrr:.2%}, Global Female Share 1988->{payload['global_female_share_1988']:.1%} to 2024->{payload['global_female_share_2024']:.1%}")
    print(f"FME>=1 growth={hi_fme.mean():+.2f} vs FME<1={lo_fme.mean():+.2f} (Mann-Whitney p={p_u:.4f}; Spearman r={rho_fme:.3f}, p={p_fme:.4f})")
    return payload


def plot_fig9_strategic_insights(
    top35: pd.DataFrame, hhi_med: float, vuln_med: float,
    global_fem: pd.DataFrame, fem_sub: pd.DataFrame, rho_fme: float, p_fme: float
) -> None:
    apply_mcm_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1))

    # (a) HHI vs Program Volatility Vulnerability Matrix
    ax = axes[0]
    q_colors = {
        "Diversified & Resilient": PALETTE["teal"],
        "Concentrated & Vulnerable": PALETTE["crimson"],
        "Specialized & Stable": PALETTE["amber"],
        "Broad & Program-Exposed": PALETTE["navy"],
    }
    for q, grp in top35.groupby("Quadrant"):
        ax.scatter(
            grp["HHI"], grp["Vulnerability"],
            s=grp["medals_12_24"] * 1.15 + 25, color=q_colors[q], alpha=0.82,
            edgecolors="#333333", linewidth=0.7, label=q
        )
    ax.axvline(hhi_med, color="#555555", linestyle="--", linewidth=1.1)
    ax.axhline(vuln_med, color="#555555", linestyle="--", linewidth=1.1)
    annot_nocs = {"USA", "CHN", "GBR", "FRA", "KEN", "JAM", "KOR", "JPN", "NED", "AUS", "CUB"}
    for _, r in top35[top35["NOC"].isin(annot_nocs)].iterrows():
        dy = 7 if r["NOC"] == "JAM" else (-10 if r["NOC"] == "KEN" else 3)
        ax.annotate(r["NOC"], (r["HHI"], r["Vulnerability"]), xytext=(4, dy), textcoords="offset points", fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Sport Concentration Index (HHI)")
    ax.set_ylabel("Program-Change Vulnerability Index ($V_c$)")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.text(-0.12, 1.04, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) Global Female Participation & Female Medal Share vs Growth
    ax2 = axes[1]
    sc = ax2.scatter(
        fem_sub["female_medal_share"] * 100.0, fem_sub["Growth_24_vs_12"],
        c=fem_sub["FME"], cmap="viridis", s=fem_sub["total_med"] * 0.9 + 25,
        edgecolors="#333333", linewidth=0.6, alpha=0.88, vmin=0.5, vmax=2.0
    )
    cbar = fig.colorbar(sc, ax=ax2, fraction=0.032, pad=0.02)
    cbar.set_label("Female Medal Efficiency (FME)", fontsize=8.8)
    z = np.polyfit(fem_sub["female_medal_share"] * 100.0, fem_sub["Growth_24_vs_12"], 1)
    xs = np.linspace(fem_sub["female_medal_share"].min() * 100.0, fem_sub["female_medal_share"].max() * 100.0, 50)
    ax2.plot(xs, np.polyval(z, xs), color=PALETTE["crimson"], linestyle="--", linewidth=1.7)
    ax2.axhline(0, color="#555555", linestyle=":", linewidth=1.0)
    for _, r in fem_sub[fem_sub["NOC"].isin(["USA", "CHN", "FRA", "AUS", "NED", "JPN", "GBR", "CAN"])].iterrows():
        ax2.annotate(r["NOC"], (r["female_medal_share"] * 100.0, r["Growth_24_vs_12"]), xytext=(4, 3), textcoords="offset points", fontsize=8.0, fontweight="bold")
    ax2.text(0.03, 0.05, f"Spearman r = {rho_fme:.3f} (p = {p_fme:.3f})\nGlobal Female Entries: 29.4% (1988) → 49.1% (2024)",
             transform=ax2.transAxes, fontsize=8.2, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F7FA", edgecolor="#CBD2D9", alpha=0.95))
    ax2.set_xlabel("Female Share of Total Medals, 2012–2024 (%)")
    ax2.set_ylabel("Total Medal Change (Paris 2024 vs. London 2012)")
    ax2.text(-0.12, 1.04, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig9_strategic_insights_matrix.pdf")


if __name__ == "__main__":
    run_problem3_insights()
