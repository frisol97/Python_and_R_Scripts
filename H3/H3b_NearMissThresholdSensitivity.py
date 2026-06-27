#!/usr/bin/env python3
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
PROFILE_DIR = ROOT_DIR / "Profiles"
GENERIC_DATA_DIR = ROOT_DIR / "data"

H3A_WORKBOOK = SCRIPT_DIR / "h3a_construct_noncapture_systematicity.xlsx"
MEANING_UNITS_FILE = GENERIC_DATA_DIR / "semantic" / "h3" / "meaning_units_tau060.csv"
ITEM_HITS_FILE = GENERIC_DATA_DIR / "semantic" / "h3" / "item_level_hits_tau060.csv"
OUTPUT_FILE = SCRIPT_DIR / "h3b_near_miss_threshold_sensitivity.xlsx"

THRESHOLD = 0.60
META_COLS = {"person_id", "unit_index", "unit_text", "n_sentences", "n_words", "tau"}


def normalize_text(text: object) -> str:
    text = html.unescape(str(text or ""))
    return " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()


def load_h3a_all_df() -> pd.DataFrame:
    df = pd.read_excel(H3A_WORKBOOK, sheet_name="all_construct_status").copy()
    df["person_id"] = df["person_id"].map(normalize_text)
    df["construct"] = df["construct"].map(normalize_text)
    return df


def load_meaning_units() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(MEANING_UNITS_FILE).copy()
    df["person_id"] = df["person_id"].map(normalize_text)
    construct_cols = [col for col in df.columns if col not in META_COLS]
    return df, construct_cols


def load_item_hits() -> pd.DataFrame:
    df = pd.read_csv(ITEM_HITS_FILE).copy()
    df["person_id"] = df["person_id"].map(normalize_text)
    df["construct"] = df["construct"].map(normalize_text)
    return df


def build_under_threshold_long(units_df: pd.DataFrame, construct_cols: list[str], h3a_all_df: pd.DataFrame) -> pd.DataFrame:
    survey_lookup = h3a_all_df[
        [
            "person_id",
            "construct",
            "survey_raw_score",
            "survey_adjusted_score",
            "adjusted_rank_desc",
            "is_reversed_construct",
            "capture_status",
            "is_not_captured",
        ]
    ].copy()

    rows: list[dict[str, object]] = []
    for _, row in units_df.iterrows():
        sims = row[construct_cols].to_numpy(dtype=float)
        best_idx = int(np.argmax(sims))
        nearest_construct = construct_cols[best_idx]
        nearest_cosine = float(sims[best_idx])
        if nearest_cosine >= THRESHOLD:
            continue

        lookup = survey_lookup.loc[
            (survey_lookup["person_id"] == row.person_id) & (survey_lookup["construct"] == nearest_construct)
        ]
        if lookup.empty:
            continue
        lookup_row = lookup.iloc[0]

        rows.append(
            {
                "person_id": row["person_id"],
                "unit_index": int(row["unit_index"]),
                "unit_label": f"unit_{int(row['unit_index']):02d}",
                "unit_text": row["unit_text"],
                "n_sentences": int(row["n_sentences"]),
                "n_words": int(row["n_words"]),
                "nearest_construct": nearest_construct,
                "nearest_cosine": nearest_cosine,
                "distance_to_threshold": THRESHOLD - nearest_cosine,
                "survey_raw_score": float(lookup_row["survey_raw_score"]),
                "survey_adjusted_score": float(lookup_row["survey_adjusted_score"]),
                "adjusted_rank_desc": float(lookup_row["adjusted_rank_desc"]),
                "is_reversed_construct": int(lookup_row["is_reversed_construct"]),
                "capture_status": lookup_row["capture_status"],
                "is_not_captured_construct": int(lookup_row["is_not_captured"]),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["person_id", "is_not_captured_construct", "nearest_cosine", "unit_index"],
        ascending=[True, False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_person_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for person_id, part in long_df.groupby("person_id", sort=False):
        not_captured = part.loc[part["is_not_captured_construct"] == 1].copy()
        rows.append(
            {
                "person_id": person_id,
                "n_under_threshold_units": int(len(part)),
                "n_under_threshold_units_nearest_not_captured_construct": int((part["is_not_captured_construct"] == 1).sum()),
                "mean_nearest_cosine_under_threshold": float(part["nearest_cosine"].mean()),
                "max_nearest_cosine_under_threshold": float(part["nearest_cosine"].max()),
                "not_captured_constructs_with_under_threshold_units": " | ".join(not_captured["nearest_construct"].drop_duplicates().tolist()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["n_under_threshold_units_nearest_not_captured_construct", "max_nearest_cosine_under_threshold", "person_id"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_construct_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for construct, part in long_df.groupby("nearest_construct", sort=False):
        rows.append(
            {
                "construct": construct,
                "n_under_threshold_units": int(len(part)),
                "n_units_from_not_captured_constructs": int((part["is_not_captured_construct"] == 1).sum()),
                "share_from_not_captured_constructs": float((part["is_not_captured_construct"] == 1).mean()),
                "mean_nearest_cosine": float(part["nearest_cosine"].mean()),
                "max_nearest_cosine": float(part["nearest_cosine"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["share_from_not_captured_constructs", "n_units_from_not_captured_constructs", "mean_nearest_cosine", "construct"],
        ascending=[False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_overview(long_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "threshold": THRESHOLD,
                "n_under_threshold_units_total": int(len(long_df)),
                "n_under_threshold_units_nearest_not_captured_construct": int((long_df["is_not_captured_construct"] == 1).sum()),
                "share_under_threshold_nearest_not_captured_construct": float((long_df["is_not_captured_construct"] == 1).mean()),
                "mean_nearest_cosine_under_threshold": float(long_df["nearest_cosine"].mean()),
                "max_nearest_cosine_under_threshold": float(long_df["nearest_cosine"].max()),
            }
        ]
    )


def build_method_check_table(units_df: pd.DataFrame, h3a_all_df: pd.DataFrame, item_hits_df: pd.DataFrame) -> pd.DataFrame:
    not_captured_df = h3a_all_df.loc[h3a_all_df["is_not_captured"] == 1].copy()
    rows: list[dict[str, object]] = []

    for row in not_captured_df.itertuples(index=False):
        person_units = units_df.loc[units_df["person_id"] == row.person_id].copy()
        construct_cosines = pd.to_numeric(person_units[row.construct], errors="coerce")
        below_cos = construct_cosines.loc[construct_cosines < THRESHOLD]

        if not below_cos.empty:
            best_idx = below_cos.idxmax()
            best_unit = person_units.loc[best_idx]
            max_below = float(below_cos.max())
            mean_below = float(below_cos.mean())
            n_below = int(len(below_cos))
        else:
            best_unit = None
            max_below = np.nan
            mean_below = np.nan
            n_below = 0

        item_part = item_hits_df.loc[
            (item_hits_df["person_id"] == row.person_id) & (item_hits_df["construct"] == row.construct)
        ].copy()
        item_scores = pd.to_numeric(item_part["response_value"], errors="coerce").dropna()

        rows.append(
            {
                "person_id": row.person_id,
                "construct": row.construct,
                "capture_status": row.capture_status,
                "adjusted_rank_desc": float(row.adjusted_rank_desc),
                "survey_raw_score": float(row.survey_raw_score),
                "survey_adjusted_score": float(row.survey_adjusted_score),
                "is_reversed_construct": int(row.is_reversed_construct),
                "n_items": int(len(item_part)),
                "n_items_with_hit_over_060": int((pd.to_numeric(item_part["any_hit_over_060"], errors="coerce").fillna(0) == 1).sum()) if "any_hit_over_060" in item_part.columns else np.nan,
                "share_items_with_hit_over_060": float(pd.to_numeric(item_part["any_hit_over_060"], errors="coerce").fillna(0).mean()) if "any_hit_over_060" in item_part.columns and len(item_part) else np.nan,
                "mean_item_response_value": float(item_scores.mean()) if not item_scores.empty else np.nan,
                "max_cosine_same_construct_overall": float(construct_cosines.max()) if not construct_cosines.empty else np.nan,
                "mean_cosine_same_construct_overall": float(construct_cosines.mean()) if not construct_cosines.empty else np.nan,
                "max_cosine_same_construct_below_060": max_below,
                "mean_cosine_same_construct_below_060": mean_below,
                "n_units_below_060_same_construct": n_below,
                "top_under_threshold_unit_label_same_construct": f"unit_{int(best_unit['unit_index']):02d}" if best_unit is not None else "",
                "top_under_threshold_unit_text_same_construct": best_unit["unit_text"] if best_unit is not None else "",
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["adjusted_rank_desc", "max_cosine_same_construct_below_060", "person_id", "construct"],
        ascending=[True, False, True, True],
        kind="stable",
    ).reset_index(drop=True)


def derive_empirical_threshold(method_df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    values = pd.to_numeric(method_df["max_cosine_same_construct_below_060"], errors="coerce").dropna()
    median_value = float(values.median())
    derived_threshold = round(median_value, 2)
    derivation_df = pd.DataFrame(
        [
            {"step": 1, "description": "Primary threshold used in H3a/H3b", "value": THRESHOLD},
            {"step": 2, "description": "Median of max_cosine_same_construct_below_060 across all H3a not-captured constructs", "value": median_value},
            {"step": 3, "description": "Empirical sensitivity threshold after rounding the median to the nearest hundredth", "value": derived_threshold},
            {"step": 4, "description": "Difference between the primary threshold and the empirical sensitivity threshold", "value": THRESHOLD - derived_threshold},
        ]
    )
    return derived_threshold, derivation_df


def aggregate_constructs(item_hits_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    work = item_hits_df.copy()
    work["hit_at_threshold"] = (pd.to_numeric(work["max_cosine"], errors="coerce") >= threshold).astype(int)
    agg = (
        work.groupby(["person_id", "construct"], as_index=False)
        .agg(
            n_items=("item_id", "count"),
            n_items_with_hit=("hit_at_threshold", "sum"),
            share_items_with_hit=("hit_at_threshold", "mean"),
            survey_raw_score=("response_value", "mean"),
        )
    )
    agg["captured"] = (agg["n_items_with_hit"] > 0).astype(int)
    agg["capture_status"] = np.where(agg["captured"] == 1, "captured", "not_captured")
    agg["threshold"] = threshold
    return agg


def build_threshold_comparison(agg060: pd.DataFrame, agg059: pd.DataFrame, baseline_h3a: pd.DataFrame, method_df: pd.DataFrame) -> pd.DataFrame:
    compare = agg060.merge(
        agg059[["person_id", "construct", "capture_status"]].rename(columns={"capture_status": "capture_status_059"}),
        on=["person_id", "construct"],
        how="left",
    ).rename(columns={"capture_status": "capture_status_060", "share_items_with_hit": "share_items_with_hit_060", "n_items_with_hit": "n_items_with_hit_060"})

    baseline_subset = baseline_h3a[[
        "person_id", "construct", "is_not_captured", "survey_raw_score", "survey_adjusted_score", "adjusted_rank_desc"
    ]].copy().rename(columns={"is_not_captured": "is_not_captured_060_from_h3a"})
    compare = compare.merge(baseline_subset, on=["person_id", "construct"], how="left")
    compare = compare.merge(
        method_df[[
            "person_id", "construct", "max_cosine_same_construct_below_060", "top_under_threshold_unit_label_same_construct", "top_under_threshold_unit_text_same_construct"
        ]],
        on=["person_id", "construct"],
        how="left",
    )
    if "survey_raw_score_x" in compare.columns and "survey_raw_score_y" in compare.columns:
        compare["survey_raw_score"] = compare["survey_raw_score_y"]
        compare = compare.drop(columns=["survey_raw_score_x", "survey_raw_score_y"])
    if "survey_adjusted_score_x" in compare.columns and "survey_adjusted_score_y" in compare.columns:
        compare["survey_adjusted_score"] = compare["survey_adjusted_score_y"]
        compare = compare.drop(columns=["survey_adjusted_score_x", "survey_adjusted_score_y"])
    compare["status_change"] = np.select(
        [
            (compare["capture_status_060"] == "not_captured") & (compare["capture_status_059"] == "captured"),
            (compare["capture_status_060"] == "captured") & (compare["capture_status_059"] == "not_captured"),
        ],
        [
            "recovered_at_059",
            "lost_at_059",
        ],
        default="unchanged",
    )
    return compare.sort_values(["status_change", "person_id", "construct"], ascending=[True, True, True], kind="stable").reset_index(drop=True)


def build_threshold_overview(threshold_comparison_df: pd.DataFrame, derived_threshold: float) -> pd.DataFrame:
    recovered = threshold_comparison_df["status_change"].eq("recovered_at_059")
    return pd.DataFrame(
        [
            {
                "primary_threshold": THRESHOLD,
                "empirical_threshold": derived_threshold,
                "n_person_construct_rows": int(len(threshold_comparison_df)),
                "n_not_captured_at_060": int((threshold_comparison_df["capture_status_060"] == "not_captured").sum()),
                "n_not_captured_at_059": int((threshold_comparison_df["capture_status_059"] == "not_captured").sum()),
                "not_capture_rate_at_060": float((threshold_comparison_df["capture_status_060"] == "not_captured").mean()),
                "not_capture_rate_at_059": float((threshold_comparison_df["capture_status_059"] == "not_captured").mean()),
                "n_recovered_at_059": int(recovered.sum()),
                "share_of_060_not_captured_recovered_at_059": float(recovered.sum() / max((threshold_comparison_df["capture_status_060"] == "not_captured").sum(), 1)),
                "mean_survey_raw_score_recovered_at_059": float(threshold_comparison_df.loc[recovered, "survey_raw_score"].mean()),
                "mean_survey_adjusted_score_recovered_at_059": float(threshold_comparison_df.loc[recovered, "survey_adjusted_score"].mean()),
            }
        ]
    )


def build_threshold_construct_summary(threshold_comparison_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for construct, part in threshold_comparison_df.groupby("construct", sort=False):
        recovered = part["status_change"] == "recovered_at_059"
        n_not_captured_060 = int((part["capture_status_060"] == "not_captured").sum())
        n_not_captured_059 = int((part["capture_status_059"] == "not_captured").sum())
        n_recovered_059 = int(recovered.sum())
        rows.append(
            {
                "construct": construct,
                "n_rows": int(len(part)),
                "n_not_captured_at_060": n_not_captured_060,
                "n_not_captured_at_059": n_not_captured_059,
                "n_recovered_at_059": n_recovered_059,
                "mean_survey_raw_score_recovered_at_059": float(part.loc[recovered, "survey_raw_score"].mean()) if recovered.any() else np.nan,
                "mean_max_same_construct_below_060_recovered": float(part.loc[recovered, "max_cosine_same_construct_below_060"].mean()) if recovered.any() else np.nan,
                "not_capture_rate_at_060": float((part["capture_status_060"] == "not_captured").mean()),
                "not_capture_rate_at_059": float((part["capture_status_059"] == "not_captured").mean()),
                "recovered_share_of_060_not_captured": float(n_recovered_059 / n_not_captured_060) if n_not_captured_060 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["n_recovered_at_059", "n_not_captured_at_060", "construct"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def write_workbook(
    overview_df: pd.DataFrame,
    person_df: pd.DataFrame,
    construct_df: pd.DataFrame,
    long_df: pd.DataFrame,
    method_check_df: pd.DataFrame,
    derivation_df: pd.DataFrame,
    threshold_overview_df: pd.DataFrame,
    threshold_construct_df: pd.DataFrame,
    threshold_compare_df: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        overview_df.to_excel(writer, index=False, sheet_name="near_miss_overview")
        person_df.to_excel(writer, index=False, sheet_name="person_summary")
        construct_df.to_excel(writer, index=False, sheet_name="construct_summary")
        method_check_df.to_excel(writer, index=False, sheet_name="method_check")
        long_df.to_excel(writer, index=False, sheet_name="under_threshold_long")
        derivation_df.to_excel(writer, index=False, sheet_name="threshold_derivation")
        threshold_overview_df.to_excel(writer, index=False, sheet_name="threshold_overview")
        threshold_construct_df.to_excel(writer, index=False, sheet_name="threshold_constructs")
        threshold_compare_df.to_excel(writer, index=False, sheet_name="threshold_compare")


def main() -> None:
    if not H3A_WORKBOOK.exists():
        raise FileNotFoundError(f"Missing H3a workbook: {H3A_WORKBOOK}")
    if not MEANING_UNITS_FILE.exists():
        raise FileNotFoundError(f"Missing meaning units file: {MEANING_UNITS_FILE}")
    if not ITEM_HITS_FILE.exists():
        raise FileNotFoundError(f"Missing H2 item hits file: {ITEM_HITS_FILE}")

    h3a_all_df = load_h3a_all_df()
    units_df, construct_cols = load_meaning_units()
    item_hits_df = load_item_hits()

    long_df = build_under_threshold_long(units_df, construct_cols, h3a_all_df)
    person_df = build_person_summary(long_df)
    construct_df = build_construct_summary(long_df)
    overview_df = build_overview(long_df)
    method_check_df = build_method_check_table(units_df, h3a_all_df, item_hits_df)

    derived_threshold, derivation_df = derive_empirical_threshold(method_check_df)
    agg060 = aggregate_constructs(item_hits_df, THRESHOLD)
    agg059 = aggregate_constructs(item_hits_df, derived_threshold)
    threshold_compare_df = build_threshold_comparison(agg060, agg059, h3a_all_df, method_check_df)
    threshold_overview_df = build_threshold_overview(threshold_compare_df, derived_threshold)
    threshold_construct_df = build_threshold_construct_summary(threshold_compare_df)

    write_workbook(
        overview_df=overview_df,
        person_df=person_df,
        construct_df=construct_df,
        long_df=long_df,
        method_check_df=method_check_df,
        derivation_df=derivation_df,
        threshold_overview_df=threshold_overview_df,
        threshold_construct_df=threshold_construct_df,
        threshold_compare_df=threshold_compare_df,
    )

    print(f"Wrote workbook: {OUTPUT_FILE}")
    print(f"H3a workbook: {H3A_WORKBOOK}")
    print(f"Meaning units file: {MEANING_UNITS_FILE}")
    print(f"Item hits file: {ITEM_HITS_FILE}")
    print(overview_df.to_string(index=False))
    print(threshold_overview_df.to_string(index=False))


if __name__ == "__main__":
    main()
