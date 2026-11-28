import re
import numpy as np
import pandas as pd

from utils import (
    DATA_RAW_DIR,
    DATA_PROC_DIR,
    SPECIAL_NOCS,
    ensure_dirs,
    update_all_results,
)

# Manual overrides for historical country names in summerOly_medal_counts.csv -> IOC NOC code
MEDAL_NAME_TO_NOC = {
    "British West Indies": "WIF",
    "FR Yugoslavia": "SCG",
    "Formosa": "TPE",
    "Taiwan": "TPE",
    "Independent Olympic Athletes": "IOA",
    "Independent Olympic Participants": "IOA",
    "ROC": "ROC",
    "United Team of Germany": "GER",
    "Mixed team": "MIX",
    "Ceylon": "SRI",
    "Russian Empire": "RUS",
    "Australasia": "ANZ",
    "Bohemia": "BOH",
    "Refugee Olympic Team": "EOR",
    "Virgin Islands": "ISV",
}

# Host country name in summerOly_hosts.csv -> IOC NOC code
HOST_COUNTRY_TO_NOC = {
    "Greece": "GRE",
    "France": "FRA",
    "United States": "USA",
    "United Kingdom": "GBR",
    "Sweden": "SWE",
    "Belgium": "BEL",
    "Netherlands": "NED",
    "Germany": "GER",
    "Finland": "FIN",
    "Australia": "AUS",
    "Italy": "ITA",
    "Japan": "JPN",
    "Mexico": "MEX",
    "West Germany": "FRG",
    "Canada": "CAN",
    "Soviet Union": "URS",
    "South Korea": "KOR",
    "Spain": "ESP",
    "China": "CHN",
    "Brazil": "BRA",
}

# Canonical IOC Sport mapping (aligning athletes.csv Sport -> summerOly_programs.csv Sport)
SPORT_TO_CANONICAL = {
    "Swimming": "Aquatics",
    "Diving": "Aquatics",
    "Water Polo": "Aquatics",
    "Synchronized Swimming": "Aquatics",
    "Artistic Swimming": "Aquatics",
    "Marathon Swimming": "Aquatics",
    "Archery": "Archery",
    "Athletics": "Athletics",
    "Badminton": "Badminton",
    "Baseball": "Baseball and Softball",
    "Softball": "Baseball and Softball",
    "Baseball/Softball": "Baseball and Softball",
    "Basketball": "Basketball",
    "3x3 Basketball": "Basketball",
    "Boxing": "Boxing",
    "Breaking": "Breaking",
    "Canoeing": "Canoeing",
    "Canoe Slalom": "Canoeing",
    "Canoe Sprint": "Canoeing",
    "Cycling": "Cycling",
    "Cycling Road": "Cycling",
    "Cycling Track": "Cycling",
    "Cycling Mountain Bike": "Cycling",
    "Cycling BMX Racing": "Cycling",
    "Cycling BMX Freestyle": "Cycling",
    "Equestrian": "Equestrian",
    "Equestrianism": "Equestrian",
    "Fencing": "Fencing",
    "Hockey": "Field hockey",
    "Football": "Football",
    "Golf": "Golf",
    "Gymnastics": "Gymnastics",
    "Artistic Gymnastics": "Gymnastics",
    "Rhythmic Gymnastics": "Gymnastics",
    "Trampolining": "Gymnastics",
    "Trampoline Gymnastics": "Gymnastics",
    "Handball": "Handball",
    "Judo": "Judo",
    "Karate": "Karate",
    "Modern Pentathlon": "Modern Pentathlon",
    "Rowing": "Rowing",
    "Rugby Sevens": "Rugby",
    "Sailing": "Sailing",
    "Shooting": "Shooting",
    "Skateboarding": "Skateboarding",
    "Sport Climbing": "Sport Climbing",
    "Surfing": "Surfing",
    "Table Tennis": "Table Tennis",
    "Taekwondo": "Taekwondo",
    "Tennis": "Tennis",
    "Triathlon": "Triathlon",
    "Volleyball": "Volleyball",
    "Beach Volleyball": "Volleyball",
    "Weightlifting": "Weightlifting",
    "Wrestling": "Wrestling",
}

# Individual / combat / measured canonical sports where single athletes can win first medals
INDIVIDUAL_SPORTS = {
    "Aquatics", "Archery", "Athletics", "Badminton", "Boxing", "Breaking",
    "Canoeing", "Cycling", "Equestrian", "Fencing", "Golf", "Gymnastics",
    "Judo", "Karate", "Modern Pentathlon", "Sailing", "Shooting",
    "Skateboarding", "Sport Climbing", "Surfing", "Table Tennis",
    "Taekwondo", "Tennis", "Triathlon", "Weightlifting", "Wrestling",
}


def resolve_comma_sport(row) -> str:
    sport = str(row["Sport"]).strip()
    if "," not in sport:
        return sport
    ev = str(row["Event"]).lower()
    if sport == "3x3 Basketball, Basketball":
        return "3x3 Basketball" if ("3x3" in ev or ev in {"women", "men"}) else "Basketball"
    if sport == "Marathon Swimming, Swimming":
        return "Marathon Swimming" if "10km" in ev else "Swimming"
    if sport == "Cycling Road, Triathlon":
        return "Triathlon" if ev in {"women's individual", "men's individual", "mixed relay"} else "Cycling Road"
    if sport.startswith("Cycling"):
        return "Cycling"
    return sport.split(",")[0].strip()


def clean_programs() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA_RAW_DIR / "summerOly_programs.csv", encoding="cp1252")
    raw["Sport"] = raw["Sport"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    raw["Discipline"] = raw["Discipline"].fillna("").astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    summary_rows = {"Total events", "Total disciplines", "Total sports"}
    prog = raw[~raw["Sport"].isin(summary_rows)].copy()
    if "1906*" in prog.columns:
        prog = prog.drop(columns=["1906*"])

    year_cols = [c for c in prog.columns if re.fullmatch(r"\d{4}", str(c))]
    for c in year_cols:
        prog[c] = (
            prog[c]
            .replace({"•": "0", "\u2022": "0"})
            .pipe(pd.to_numeric, errors="coerce")
            .fillna(0.0)
        )

    prog_long = prog.melt(
        id_vars=["Sport", "Discipline", "Code"],
        value_vars=year_cols,
        var_name="Year",
        value_name="Events",
    )
    prog_long["Year"] = prog_long["Year"].astype(int)
    sport_prog = (
        prog_long.groupby(["Sport", "Year"], as_index=False)["Events"]
        .sum()
        .rename(columns={"Sport": "Canonical_Sport", "Events": "events_in_prog"})
    )
    sport_prog.to_csv(DATA_PROC_DIR / "clean_programs.csv", index=False)

    tot_row = raw[raw["Sport"] == "Total events"][year_cols].iloc[0]
    prog_totals = pd.DataFrame({
        "Year": [int(c) for c in year_cols],
        "total_events_official": [float(tot_row[c]) for c in year_cols],
    })
    return sport_prog, prog_totals


def clean_hosts() -> pd.DataFrame:
    hosts = pd.read_csv(DATA_RAW_DIR / "summerOly_hosts.csv")
    hosts["Host"] = hosts["Host"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    hosts = hosts[~hosts["Host"].str.contains("Cancelled", case=False, na=False)].copy()
    hosts["Host_clean"] = hosts["Host"].str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()
    hosts["City"] = hosts["Host_clean"].apply(lambda x: x.split(",")[0].strip())
    hosts["Country"] = hosts["Host_clean"].apply(lambda x: x.split(",")[-1].strip())
    hosts["Host_NOC"] = hosts["Country"].map(HOST_COUNTRY_TO_NOC)
    if hosts["Host_NOC"].isna().any():
        missing = hosts[hosts["Host_NOC"].isna()][["Year", "Country"]].to_dict("records")
        raise ValueError(f"Unmapped host countries: {missing}")
    hosts[["Year", "City", "Country", "Host_NOC"]].to_csv(DATA_PROC_DIR / "clean_hosts.csv", index=False)
    return hosts[["Year", "City", "Country", "Host_NOC"]]


def build_panels():
    ensure_dirs()
    sport_prog, prog_totals = clean_programs()
    hosts = clean_hosts()

    medals = pd.read_csv(DATA_RAW_DIR / "summerOly_medal_counts.csv")
    medals["NOC_clean"] = medals["NOC"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    unique_clean_med_nocs = medals["NOC_clean"].nunique()

    ath = pd.read_csv(DATA_RAW_DIR / "summerOly_athletes.csv")
    ath["Team"] = ath["Team"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    ath["Sport"] = ath["Sport"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    ath["Event"] = ath["Event"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()

    # Remove 1906 Intercalated Games
    ath = ath[ath["Year"] != 1906].copy()

    # Map medal_counts Country Name -> NOC code using athletes Team->NOC majority + overrides
    team_noc_map = (
        ath.groupby("Team")["NOC"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    team_noc_map.update(MEDAL_NAME_TO_NOC)
    medals["NOC_code"] = medals["NOC_clean"].map(team_noc_map)
    unmapped_1960 = medals[(medals["Year"] >= 1960) & (medals["NOC_code"].isna())]["NOC_clean"].unique().tolist()
    if unmapped_1960:
        raise ValueError(f"Unmapped 1960+ medal NOC names: {unmapped_1960}")

    # Canonical NOC entity mapping for sovereign continuity (e.g. ROC -> RUS for historical feature tracking, keeping raw_NOC too)
    # Note: Keep ROC separate flag or unified? In 2024 RUS/ROC banned, AIN neutral. For historical continuity in Russia regression, keep NOC_entity
    medals_agg = (
        medals.groupby(["NOC_code", "Year"], as_index=False)[["Gold", "Silver", "Bronze", "Total"]]
        .sum()
        .rename(columns={"NOC_code": "NOC"})
    )

    # Resolve comma sports & map to Canonical_Sport
    ath["Sport_resolved"] = ath.apply(resolve_comma_sport, axis=1)
    ath["Canonical_Sport"] = ath["Sport_resolved"].map(SPORT_TO_CANONICAL)
    unmapped_sports_1960 = ath[(ath["Year"] >= 1960) & (ath["Canonical_Sport"].isna())]["Sport_resolved"].unique().tolist()
    if unmapped_sports_1960:
        raise ValueError(f"Unmapped 1960+ sports: {unmapped_sports_1960}")

    # Filter 1960+ for core panels
    ath60 = ath[ath["Year"] >= 1960].copy()
    ath60["is_female"] = (ath60["Sex"] == "F").astype(int)
    ath60["is_indiv"] = ath60["Canonical_Sport"].isin(INDIVIDUAL_SPORTS).astype(int)

    # Country x Year athlete participation stats
    cy_ath = ath60.groupby(["NOC", "Year"], as_index=False).agg(
        athletes=("Name", "nunique"),
        entries=("Event", "count"),
        sports_count=("Canonical_Sport", "nunique"),
        female_entries=("is_female", "sum"),
        indiv_entries=("is_indiv", "sum"),
    )
    cy_ath["female_share"] = cy_ath["female_entries"] / cy_ath["entries"].clip(lower=1)
    cy_ath["indiv_share"] = cy_ath["indiv_entries"] / cy_ath["entries"].clip(lower=1)

    # Ensure any NOC in medal_counts >=1960 is also included even if missing in athletes (should be 0)
    panel_cy = pd.merge(cy_ath, medals_agg[medals_agg["Year"] >= 1960], on=["NOC", "Year"], how="outer")
    for col in ["Gold", "Silver", "Bronze", "Total"]:
        panel_cy[col] = panel_cy[col].fillna(0).astype(int)
    for col in ["athletes", "entries", "sports_count", "female_entries", "indiv_entries"]:
        panel_cy[col] = panel_cy[col].fillna(0).astype(int)
    for col in ["female_share", "indiv_share"]:
        panel_cy[col] = panel_cy[col].fillna(0.0)

    # Attach 3-stage host indicators (using clean_hosts including 2028 USA)
    host_year_to_noc = dict(zip(hosts["Year"], hosts["Host_NOC"]))
    panel_cy["host_curr"] = panel_cy.apply(lambda r: int(host_year_to_noc.get(r["Year"], "") == r["NOC"]), axis=1)
    panel_cy["host_pre"] = panel_cy.apply(lambda r: int(host_year_to_noc.get(r["Year"] + 4, "") == r["NOC"]), axis=1)
    panel_cy["host_post"] = panel_cy.apply(lambda r: int(host_year_to_noc.get(r["Year"] - 4, "") == r["NOC"]), axis=1)
    panel_cy["boycott"] = panel_cy["Year"].isin([1980, 1984]).astype(int)
    panel_cy["is_special_noc"] = panel_cy["NOC"].isin(SPECIAL_NOCS).astype(int)

    # Historical cumulative medals up to t-4 (zero-medal status BEFORE year t)
    # Use full 1896-2024 athlete + medal history so pre-1960 medalists are NOT misclassified as zero-medal!
    ever_med_years_ath = ath[ath["Medal"] != "No medal"].groupby("NOC")["Year"].min().to_dict()
    ever_med_years_cnt = medals[medals["Total"] > 0].groupby("NOC_code")["Year"].min().to_dict()
    first_medal_year = {}
    for noc in set(ath["NOC"].unique()).union(set(medals["NOC_code"].dropna().unique())):
        y1 = ever_med_years_ath.get(noc, 9999)
        y2 = ever_med_years_cnt.get(noc, 9999)
        first_medal_year[noc] = min(y1, y2)

    panel_cy["first_medal_year"] = panel_cy["NOC"].map(first_medal_year).fillna(9999).astype(int)
    panel_cy["was_zero_before_t"] = (panel_cy["first_medal_year"] >= panel_cy["Year"]).astype(int)
    panel_cy["won_first_medal_at_t"] = (panel_cy["first_medal_year"] == panel_cy["Year"]).astype(int)

    # Merge total events in program
    panel_cy = panel_cy.merge(prog_totals, on="Year", how="left")
    panel_cy = panel_cy.sort_values(["NOC", "Year"]).reset_index(drop=True)
    panel_cy.to_csv(DATA_PROC_DIR / "panel_country_year.csv", index=False)

    # Country x Canonical_Sport x Year panel (deduplicated medals)
    ath60_med = ath60[ath60["Medal"] != "No medal"].drop_duplicates(
        subset=["Year", "NOC", "Canonical_Sport", "Event", "Medal"]
    )
    csy_med = ath60_med.groupby(["NOC", "Canonical_Sport", "Year"], as_index=False).agg(
        sport_medals=("Medal", "count"),
        sport_gold=("Medal", lambda s: int((s == "Gold").sum())),
    )
    csy_ath = ath60.groupby(["NOC", "Canonical_Sport", "Year"], as_index=False).agg(
        athletes=("Name", "nunique"),
        entries=("Event", "count"),
        female_share=("is_female", "mean"),
    )
    panel_csy = pd.merge(csy_ath, csy_med, on=["NOC", "Canonical_Sport", "Year"], how="left")
    panel_csy["sport_medals"] = panel_csy["sport_medals"].fillna(0).astype(int)
    panel_csy["sport_gold"] = panel_csy["sport_gold"].fillna(0).astype(int)
    panel_csy = panel_csy.merge(sport_prog, on=["Canonical_Sport", "Year"], how="left")
    panel_csy["events_in_prog"] = panel_csy["events_in_prog"].fillna(0.0)

    # Identify newly introduced/reintroduced sport vs t-4
    sp_prev = sport_prog.copy()
    sp_prev["Year"] = sp_prev["Year"] + 4
    sp_prev = sp_prev.rename(columns={"events_in_prog": "events_prev"})
    sport_new = sport_prog.merge(sp_prev, on=["Canonical_Sport", "Year"], how="left")
    sport_new["events_prev"] = sport_new["events_prev"].fillna(0.0)
    sport_new["is_new_sport"] = ((sport_new["events_in_prog"] > 0) & (sport_new["events_prev"] == 0)).astype(int)
    panel_csy = panel_csy.merge(sport_new[["Canonical_Sport", "Year", "is_new_sport"]], on=["Canonical_Sport", "Year"], how="left")
    panel_csy["is_new_sport"] = panel_csy["is_new_sport"].fillna(0).astype(int)
    panel_csy["host_curr"] = panel_csy.apply(lambda r: int(host_year_to_noc.get(r["Year"], "") == r["NOC"]), axis=1)
    panel_csy = panel_csy.sort_values(["NOC", "Canonical_Sport", "Year"]).reset_index(drop=True)
    panel_csy.to_csv(DATA_PROC_DIR / "panel_country_sport_year.csv", index=False)

    # Sex-specific discipline panel (all years 1960+, plus Gymnastics/Volleyball full history from 1952+ for Karolyi/Lang Ping SCM)
    ath_52 = ath[ath["Year"] >= 1952].copy()
    ath_52_med = ath_52[ath_52["Medal"] != "No medal"].drop_duplicates(
        subset=["Year", "NOC", "Sport_resolved", "Sex", "Event", "Medal"]
    )
    ssy_med = ath_52_med.groupby(["NOC", "Canonical_Sport", "Sport_resolved", "Sex", "Year"], as_index=False).agg(
        medals=("Medal", "count"),
        gold=("Medal", lambda s: int((s == "Gold").sum())),
    )
    ssy_ath = ath_52.groupby(["NOC", "Canonical_Sport", "Sport_resolved", "Sex", "Year"], as_index=False).agg(
        athletes=("Name", "nunique"),
        entries=("Event", "count"),
    )
    panel_ssy = pd.merge(ssy_ath, ssy_med, on=["NOC", "Canonical_Sport", "Sport_resolved", "Sex", "Year"], how="left")
    panel_ssy["medals"] = panel_ssy["medals"].fillna(0).astype(int)
    panel_ssy["gold"] = panel_ssy["gold"].fillna(0).astype(int)
    panel_ssy.to_csv(DATA_PROC_DIR / "panel_sport_sex_year.csv", index=False)

    # Verification assertions
    assert unique_clean_med_nocs == 164, f"Expected 164 clean medal NOCs, got {unique_clean_med_nocs}"
    gold_2024_official = int(medals[medals["Year"] == 2024]["Gold"].sum())
    ain_gold_2024 = int(
        ath[(ath["Year"] == 2024) & (ath["NOC"] == "AIN") & (ath["Medal"] == "Gold")]
        .drop_duplicates(subset=["Event", "Medal"])
        .shape[0]
    )
    prog_2024 = int(prog_totals[prog_totals["Year"] == 2024]["total_events_official"].iloc[0])
    assert gold_2024_official == 328 and ain_gold_2024 == 1 and (gold_2024_official + ain_gold_2024 == prog_2024 == 329)

    active_2024_sovereign = set(panel_cy[(panel_cy["Year"] == 2024) & (panel_cy["is_special_noc"] == 0)]["NOC"])
    zero_after_2024 = [
        noc for noc in active_2024_sovereign if first_medal_year.get(noc, 9999) > 2024
    ]
    assert len(zero_after_2024) == 65, f"Expected 65 zero-medal sovereign NOCs in 2024 (SAM has 2008 Silver in medal_counts), got {len(zero_after_2024)}"

    summary = {
        "unique_clean_medal_nocs": unique_clean_med_nocs,
        "gold_2024_official": gold_2024_official,
        "ain_gold_2024": ain_gold_2024,
        "total_events_2024": prog_2024,
        "active_2024_total_nocs": int(panel_cy[panel_cy["Year"] == 2024]["NOC"].nunique()),
        "active_2024_sovereign_nocs": len(active_2024_sovereign),
        "zero_medal_sovereign_2024": len(zero_after_2024),
        "panel_cy_rows": int(len(panel_cy)),
        "panel_csy_rows": int(len(panel_csy)),
        "panel_ssy_rows": int(len(panel_ssy)),
    }
    update_all_results("preprocess", summary)
    print("PREPROCESS VERIFIED:", summary)


if __name__ == "__main__":
    build_panels()
