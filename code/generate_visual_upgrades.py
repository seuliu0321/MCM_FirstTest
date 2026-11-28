import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath

from utils import (
    DATA_PROC_DIR,
    RESULTS_DIR,
    PALETTE,
    apply_mcm_style,
    save_fig,
)


def plot_fig0_olympic_eda_hook() -> None:
    """Create Fig 0: Historical Olympic expansion & 65 zero-medal sovereign frontier."""
    apply_mcm_style()
    clean_prog = pd.read_csv(DATA_PROC_DIR / "clean_programs.csv")
    panel_cy = pd.read_csv(DATA_PROC_DIR / "panel_country_year.csv")
    probs = pd.read_csv(RESULTS_DIR / "p1_first_medal_probs.csv")

    # Panel (a) data: total events & active sovereign NOCs by edition
    ev_yr = (
        clean_prog.groupby("Year", as_index=False)["events_in_prog"]
        .sum()
        .sort_values("Year")
    )
    sov_yr = (
        panel_cy[(panel_cy["is_special_noc"] == 0) & (panel_cy["athletes"] > 0)]
        .groupby("Year", as_index=False)["NOC"]
        .nunique()
        .rename(columns={"NOC": "active_nocs"})
    )
    hist = ev_yr.merge(sov_yr, on="Year", how="inner").sort_values("Year")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (a) Dual-Axis Historical Expansion + Modern Window
    ax = axes[0]
    ax.axvspan(1978, 1986, color="#FCEAEA", alpha=0.75, zorder=0)
    ax.axvspan(1987, 2026, color="#E8F6F3", alpha=0.65, zorder=0)
    ax.axvline(1988, color=PALETTE["teal"], linestyle="--", linewidth=1.2, zorder=1)

    l1 = ax.plot(hist["Year"], hist["events_in_prog"], color=PALETTE["navy"], linewidth=2.2,
                 marker="s", markersize=3.5, label="Official Programme Events (Left)", zorder=3)
    ax.fill_between(hist["Year"], 0, hist["events_in_prog"], color=PALETTE["navy"], alpha=0.12, zorder=2)
    ax.set_xlabel("Olympic Edition Year")
    ax.set_ylabel("Official Programme Events", color=PALETTE["navy"], fontweight="bold")
    ax.tick_params(axis="y", labelcolor=PALETTE["navy"])
    ax.set_ylim(0, 395)
    ax.set_xlim(1892, 2028)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.grid(False)
    l2 = ax_r.plot(hist["Year"], hist["active_nocs"], color=PALETTE["crimson"], linewidth=2.0,
                   linestyle="-", marker="o", markersize=3.5, label="Active Sovereign NOCs (Right)", zorder=4)
    ax_r.set_ylabel("Active Sovereign NOCs", color=PALETTE["crimson"], fontweight="bold")
    ax_r.tick_params(axis="y", labelcolor=PALETTE["crimson"])
    ax_r.set_ylim(0, 245)

    # Annotations for regimes & 2024 peak
    ax.text(1977, 368, "Boycott\nEra", ha="right", va="top", fontsize=7.6, fontweight="bold", color=PALETTE["crimson"])
    ax.text(2007, 368, "Modern Stationarity Window\n(1988–2024, 10 Games)", ha="center", va="top",
            fontsize=7.9, fontweight="bold", color=PALETTE["teal"])
    last = hist.iloc[-1]
    ax.annotate(f"Paris 2024:\n{int(last['events_in_prog'])} Events\n{int(last['active_nocs'])} NOCs",
                xy=(last["Year"], last["events_in_prog"]), xytext=(1958, 285),
                arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.1),
                fontsize=7.9, fontweight="bold", color=PALETTE["dark_text"],
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=PALETTE["navy"], alpha=0.95))

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper left", fontsize=7.9, framealpha=0.94)
    ax.text(-0.12, 1.04, "(a)", transform=ax.transAxes, fontsize=11.5, fontweight="bold")

    # (b) Zero-Medal Sovereign Frontier (N = 65)
    ax2 = axes[1]
    probs["p_pct"] = probs["P_First_Medal"] * 100.0
    # Subtle deterministic micro-jitter for identical (athletes, sports) integer pairs
    rng = np.random.default_rng(42)
    y_jit = probs["sports_2024"].astype(float) + rng.uniform(-0.14, 0.14, size=len(probs))

    ax2.axhspan(4.65, 8.35, color="#E8F6F3", alpha=0.55, zorder=0)
    ax2.axhline(4.65, color=PALETTE["teal"], linestyle="--", linewidth=1.1, zorder=1)
    ax2.text(1.04, 8.15, "High-Opportunity Multi-Sport Zone (≥ 5 Sports)",
             fontsize=7.9, fontweight="bold", color=PALETTE["teal"], va="top")

    sc = ax2.scatter(
        probs["athletes_2024"], y_jit,
        c=probs["p_pct"], cmap="YlGnBu", s=probs["p_pct"] * 28 + 32,
        edgecolors="#1F2933", linewidth=0.7, alpha=0.90, vmin=0.5, vmax=11.0, zorder=3
    )
    cbar = fig.colorbar(sc, ax=ax2, fraction=0.036, pad=0.025)
    cbar.set_label("2028 First-Medal Probability (%)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)

    callout_offsets = {
        "LBN": (-48, 12),
        "ANG": (-14, -24),
        "PLE": (14, -6),
        "GUM": (-62, -2),
        "NEP": (14, -18),
        "ESA": (-52, -6),
        "GUI": (-42, -14),
    }
    for idx, r in probs[probs["NOC"].isin(callout_offsets.keys())].iterrows():
        dx, dy = callout_offsets[r["NOC"]]
        ax2.annotate(
            f"{r['NOC']} ({r['p_pct']:.1f}%)",
            (r["athletes_2024"], y_jit.loc[idx]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.7, fontweight="bold", color=PALETTE["dark_text"],
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75), zorder=5
        )

    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 5, 10, 20, 30])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_xlim(0.95, 36)
    ax2.set_ylim(0.5, 8.35)
    ax2.set_yticks([1, 2, 3, 4, 5, 6, 7])
    ax2.set_xlabel("2024 Delegation Size (Athletes, Log Scale)")
    ax2.set_ylabel("2024 Sport Breadth (Canonical Sports)")
    ax2.text(0.97, 0.05, f"N = {len(probs)} Active Zero-Medal NOCs\nMean Hazard Prior = 5.97%",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.9,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F5F7FA", edgecolor="#CBD2D9", alpha=0.95))
    ax2.text(-0.12, 1.04, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig0_olympic_eda_hook.pdf")


def _draw_bezier_ribbon(ax, x0, x1, y0_lo, y0_hi, y1_lo, y1_hi, color, alpha=0.38):
    """Draw a smooth cubic-Bezier Sankey flow band between two vertical segments."""
    xm = (x0 + x1) / 2.0
    verts = [
        (x0, y0_lo),
        (xm, y0_lo),
        (xm, y1_lo),
        (x1, y1_lo),
        (x1, y1_hi),
        (xm, y1_hi),
        (xm, y0_hi),
        (x0, y0_hi),
        (x0, y0_lo),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=2)
    ax.add_patch(patch)


def plot_fig8b_cios_sankey_radar() -> None:
    """Create Fig 8b: Multi-level CIOS Bezier Sankey (a) + 3-Country 4D Radar Profiles (b)."""
    apply_mcm_style()
    rec_df = pd.read_csv(RESULTS_DIR / "p2_three_countries_rec.csv")
    sub = rec_df[rec_df["Rec_Rank"] <= 2].copy().reset_index(drop=True)

    # Exact weighted driver contributions (0.30*E_norm + 0.30*A_norm + 0.25*Headroom + 0.15*Gap_conv = CIOS)
    sub["w_E"] = 0.30 * sub["E_norm"]
    sub["w_A"] = 0.30 * sub["A_norm"]
    sub["w_H"] = 0.25 * sub["Headroom"]
    sub["w_G"] = 0.15 * sub["Gap_conv"]
    sub["CIOS_sum"] = sub["w_E"] + sub["w_A"] + sub["w_H"] + sub["w_G"]

    fig = plt.figure(figsize=(13.4, 7.0))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.48, 1.0], wspace=0.20)

    # -------- (a) Multi-Level CIOS Decision Sankey --------
    ax = fig.add_subplot(gs_outer[0, 0])
    ax.axis("off")

    drivers = [
        ("w_E", "Event Pool\n(30% weight)", "#3B6998"),
        ("w_A", "Athlete Base\n(30% weight)", "#2A9D8F"),
        ("w_H", "Headroom\n(25% weight)", "#E9A825"),
        ("w_G", "Conv. Gap\n(15% weight)", "#6D597A"),
    ]
    nocs = [
        ("USA", "USA\n(Host)", PALETTE["navy"]),
        ("BRA", "BRA\n(Contender)", PALETTE["teal"]),
        ("IND", "IND\n(Emerging)", PALETTE["amber"]),
    ]
    sports = []
    for _, r in sub.iterrows():
        sports.append((
            f"{r['NOC']}_{r['Canonical_Sport']}",
            f"{r['NOC']}: {r['Canonical_Sport']} (+{r['Expected_Added_Total']:.2f})",
            r["NOC"],
            r["CIOS_sum"],
            r["CIOS"],
        ))

    total_flow = sub["CIOS_sum"].sum()
    gap1, gap2, gap3 = 0.16, 0.22, 0.11

    def layout_column(vals, gap):
        # Returns list of (y_lo, y_hi) placed from top down starting near y_top
        tot_h = sum(vals) + gap * (len(vals) - 1)
        cur = tot_h
        spans = []
        for v in vals:
            spans.append((cur - v, cur))
            cur -= (v + gap)
        return spans, tot_h

    d_vals = [sub[d[0]].sum() for d in drivers]
    n_vals = [sub[sub["NOC"] == n[0]]["CIOS_sum"].sum() for n in nocs]
    s_vals = [s[3] for s in sports]

    d_spans_raw, h1 = layout_column(d_vals, gap1)
    n_spans_raw, h2 = layout_column(n_vals, gap2)
    s_spans_raw, h3 = layout_column(s_vals, gap3)
    max_h = max(h1, h2, h3)

    # Center each column vertically
    d_spans = [(y0 + (max_h - h1) / 2, y1 + (max_h - h1) / 2) for y0, y1 in d_spans_raw]
    n_spans = [(y0 + (max_h - h2) / 2, y1 + (max_h - h2) / 2) for y0, y1 in n_spans_raw]
    s_spans = [(y0 + (max_h - h3) / 2, y1 + (max_h - h3) / 2) for y0, y1 in s_spans_raw]

    x_cols = [0.0, 1.0, 2.0]
    bar_w = 0.085

    # Track current top pointers for smooth stacking without ribbon overlap
    d_ptr = [sp[1] for sp in d_spans]
    n_in_ptr = [sp[1] for sp in n_spans]
    n_out_ptr = [sp[1] for sp in n_spans]

    # Ribbons: Col 1 (Drivers) -> Col 2 (NOCs)
    for di, (d_col, _, d_hex) in enumerate(drivers):
        for ni, (noc_code, _, _) in enumerate(nocs):
            flow = sub[sub["NOC"] == noc_code][d_col].sum()
            y0_hi = d_ptr[di]
            y0_lo = y0_hi - flow
            d_ptr[di] = y0_lo

            y1_hi = n_in_ptr[ni]
            y1_lo = y1_hi - flow
            n_in_ptr[ni] = y1_lo

            _draw_bezier_ribbon(ax, x_cols[0] + bar_w, x_cols[1], y0_lo, y0_hi, y1_lo, y1_hi, d_hex, alpha=0.38)

    # Ribbons: Col 2 (NOCs) -> Col 3 (Target Sports)
    noc_idx_map = {"USA": 0, "BRA": 1, "IND": 2}
    noc_color_map = {"USA": PALETTE["navy"], "BRA": PALETTE["teal"], "IND": PALETTE["amber"]}
    for si, (_, _, noc_code, flow, _) in enumerate(sports):
        ni = noc_idx_map[noc_code]
        y0_hi = n_out_ptr[ni]
        y0_lo = y0_hi - flow
        n_out_ptr[ni] = y0_lo
        y1_lo, y1_hi = s_spans[si]
        _draw_bezier_ribbon(ax, x_cols[1] + bar_w, x_cols[2], y0_lo, y0_hi, y1_lo, y1_hi, noc_color_map[noc_code], alpha=0.42)

    # Draw node boxes + labels
    for (y0, y1), (_, lbl, col) in zip(d_spans, drivers):
        rect = FancyBboxPatch((x_cols[0], y0), bar_w, y1 - y0, boxstyle="round,pad=0.008,rounding_size=0.015",
                              facecolor=col, edgecolor="#1F2933", linewidth=0.7, zorder=4)
        ax.add_patch(rect)
        ax.text(x_cols[0] - 0.04, (y0 + y1) / 2, lbl, ha="right", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["dark_text"])

    for (y0, y1), (_, lbl, col) in zip(n_spans, nocs):
        rect = FancyBboxPatch((x_cols[1], y0), bar_w, y1 - y0, boxstyle="round,pad=0.008,rounding_size=0.015",
                              facecolor=col, edgecolor="#1F2933", linewidth=0.8, zorder=4)
        ax.add_patch(rect)
        ax.text(x_cols[1] + bar_w / 2, y1 + 0.05, lbl.replace("\n", " "), ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=col, lw=0.7, alpha=0.95), zorder=5)

    for (y0, y1), (_, lbl, noc_code, _, cios_val) in zip(s_spans, sports):
        col = noc_color_map[noc_code]
        rect = FancyBboxPatch((x_cols[2], y0), bar_w, y1 - y0, boxstyle="round,pad=0.008,rounding_size=0.015",
                              facecolor=col, edgecolor="#1F2933", linewidth=0.7, zorder=4)
        ax.add_patch(rect)
        ax.text(x_cols[2] + bar_w + 0.04, (y0 + y1) / 2, f"{lbl}\n[CIOS={cios_val:.2f}]",
                ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["dark_text"])

    ax.text(x_cols[0] + bar_w / 2, max_h + 0.30, "CIOS Drivers", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])
    ax.text(x_cols[1] + bar_w / 2, max_h + 0.30, "Target NOCs", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])
    ax.text(x_cols[2] + bar_w / 2, max_h + 0.30, "Recommended Sports", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])

    ax.set_xlim(-0.56, 3.12)
    ax.set_ylim(-0.18, max_h + 0.48)
    ax.text(-0.02, 1.01, "(a) Multi-Level CIOS Contribution Flow", transform=ax.transAxes, fontsize=10.8, fontweight="bold")

    # -------- (b) Three-Country 4D CIOS Profile Radars --------
    gs_right = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_outer[0, 1], hspace=0.48)
    categories = ["Event Pool\n($\\tilde{E}$)", "Athlete Base\n($\\tilde{A}$)", "Headroom", "Conv. Gap"]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    country_meta = [
        ("USA", "USA (2028 Host)", PALETTE["navy"], "#7FA6C9"),
        ("BRA", "Brazil (Contender)", PALETTE["teal"], "#88C9BF"),
        ("IND", "India (Emerging)", PALETTE["amber"], "#F4D078"),
    ]

    for idx, (noc_code, title_txt, col_main, col_sec) in enumerate(country_meta):
        ax_r = fig.add_subplot(gs_right[idx, 0], polar=True)
        c_rows = sub[sub["NOC"] == noc_code].sort_values("Rec_Rank")
        ax_r.set_theta_offset(np.pi / 4.0)
        ax_r.set_theta_direction(-1)
        ax_r.set_ylim(0, 1.05)
        ax_r.set_yticks([0.25, 0.50, 0.75, 1.00])
        ax_r.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6.8, color="#64748B")
        ax_r.set_rlabel_position(22.5)
        ax_r.set_xticks(angles[:-1])
        ax_r.set_xticklabels(categories, fontsize=7.9, fontweight="bold", color=PALETTE["dark_text"])
        ax_r.tick_params(axis="x", pad=4)
        ax_r.grid(color="#CBD2D9", linestyle="--", linewidth=0.7, alpha=0.8)
        ax_r.spines["polar"].set_color("#9AA5B1")
        ax_r.spines["polar"].set_linewidth(0.8)

        styles = [
            ("-", col_main, 0.28, 2.0),
            ("--", PALETTE["crimson"], 0.10, 1.7),
        ]
        for r_idx, (_, row) in enumerate(c_rows.iterrows()):
            vals = [row["E_norm"], row["A_norm"], row["Headroom"], row["Gap_conv"]]
            vals += vals[:1]
            ls, lc, fa, lw = styles[r_idx]
            ax_r.plot(angles, vals, linestyle=ls, color=lc, linewidth=lw, marker="o", markersize=3.8,
                      label=f"#{int(row['Rec_Rank'])} {row['Canonical_Sport']} ({row['CIOS']:.2f})")
            ax_r.fill(angles, vals, color=lc, alpha=fa)

        ax_r.set_title(title_txt, fontsize=9.2, fontweight="bold", color=col_main, pad=8, loc="left")
        ax_r.legend(loc="upper left", bbox_to_anchor=(1.08, 1.02), fontsize=7.5, frameon=True)

    fig.text(0.60, 0.965, "(b) 4D CIOS Opportunity Profiles", fontsize=10.8, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.90, top=0.92, bottom=0.04)
    save_fig(fig, "fig8b_cios_sankey_radar.pdf")


def main() -> None:
    plot_fig0_olympic_eda_hook()
    plot_fig8b_cios_sankey_radar()
    print("Generated fig0_olympic_eda_hook.pdf and fig8b_cios_sankey_radar.pdf successfully.")


if __name__ == "__main__":
    main()
