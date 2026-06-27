#!/usr/bin/env python3
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
GENERIC_DATA_DIR = ROOT_DIR / "data"

SURVEY_ITEMS_FILE = GENERIC_DATA_DIR / "survey" / "survey_items.xlsx"
SURVEY_RESPONSES_FILE = GENERIC_DATA_DIR / "survey" / "survey_responses.xlsx"
OUTPUT_FILE = SCRIPT_DIR / "survey_profile.xlsx"


def normalize_text(text: object) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_item_id(column_name: object) -> int | None:
    if isinstance(column_name, (int, np.integer)):
        return int(column_name)
    text = normalize_text(column_name)
    if text.isdigit():
        return int(text)
    return None


def find_first_column(columns: list[str], candidates: list[str]) -> str | None:
    normalized = {normalize_text(column).lower(): column for column in columns}
    for candidate in candidates:
        match = normalized.get(candidate.lower())
        if match is not None:
            return match
    return None


def find_survey_sheet(response_file: Path) -> str:
    workbook = pd.ExcelFile(response_file)
    for sheet_name in workbook.sheet_names:
        preview = pd.read_excel(response_file, sheet_name=sheet_name, nrows=5)
        columns = list(preview.columns)
        participant_col = find_first_column(
            [str(column) for column in columns],
            ["participant_id", "person_id", "respondent_id", "navn", "name"],
        )
        has_item_cols = any(parse_item_id(column) is not None for column in columns)
        if participant_col is not None and has_item_cols:
            return sheet_name
    raise ValueError(f"Could not find a survey data sheet in {response_file}")


def load_survey_items() -> tuple[pd.DataFrame, list[str]]:
    items_df = pd.read_excel(SURVEY_ITEMS_FILE).copy()
    required_columns = {"item_id", "survey_text", "construct"}
    missing = sorted(required_columns - set(items_df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {SURVEY_ITEMS_FILE.name}: {', '.join(missing)}")

    items_df["item_id"] = pd.to_numeric(items_df["item_id"], errors="coerce")
    items_df["survey_text"] = items_df["survey_text"].map(normalize_text)
    items_df["construct"] = items_df["construct"].map(normalize_text)
    items_df = items_df.dropna(subset=["item_id", "survey_text", "construct"]).copy()
    items_df["item_id"] = items_df["item_id"].astype(int)
    construct_order = items_df["construct"].drop_duplicates().tolist()
    return items_df.sort_values("item_id").reset_index(drop=True), construct_order


def load_survey_responses() -> tuple[pd.DataFrame, list[int], list[str]]:
    sheet_name = find_survey_sheet(SURVEY_RESPONSES_FILE)
    df = pd.read_excel(SURVEY_RESPONSES_FILE, sheet_name=sheet_name).copy()
    participant_col = find_first_column(
        [str(column) for column in df.columns],
        ["participant_id", "person_id", "respondent_id", "navn", "name"],
    )
    if participant_col is None:
        raise ValueError(f"Could not identify a participant column in {SURVEY_RESPONSES_FILE.name}")
    if "submission_id" not in df.columns:
        raise ValueError(f"Missing required column in {SURVEY_RESPONSES_FILE.name}: submission_id")

    item_columns = [column for column in df.columns if parse_item_id(column) is not None]
    item_ids = sorted(parse_item_id(column) for column in item_columns if parse_item_id(column) is not None)
    rename_map = {column: parse_item_id(column) for column in item_columns}
    keep_columns = ["submission_id", participant_col] + item_columns

    df = df[keep_columns].rename(columns=rename_map).copy()
    df["submission_id"] = pd.to_numeric(df["submission_id"], errors="coerce").astype("Int64")
    df["person_id"] = df[participant_col].map(normalize_text)
    for item_id in item_ids:
        df[item_id] = pd.to_numeric(df[item_id], errors="coerce")

    df = df.dropna(subset=["person_id"]).copy()
    person_order = df["person_id"].drop_duplicates().tolist()
    return df, item_ids, person_order


def rank_desc(series: pd.Series) -> pd.Series:
    return series.rank(method="min", ascending=False)


def build_survey_outputs(
    response_df: pd.DataFrame,
    item_ids: list[int],
    items_df: pd.DataFrame,
    construct_order: list[str],
    person_order: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    item_long_df = response_df.melt(
        id_vars=["submission_id", "person_id"],
        value_vars=item_ids,
        var_name="item_id",
        value_name="response",
    )
    item_long_df["item_id"] = pd.to_numeric(item_long_df["item_id"], errors="coerce").astype(int)
    item_long_df = item_long_df.merge(items_df, on="item_id", how="inner")
    item_long_df = item_long_df.sort_values(["person_id", "item_id"], kind="stable").reset_index(drop=True)

    construct_means_df = (
        item_long_df.groupby(["person_id", "submission_id", "construct"], as_index=False)
        .agg(
            construct_mean=("response", "mean"),
            n_items=("item_id", "count"),
            item_ids=("item_id", lambda x: " | ".join(str(int(v)) for v in x)),
            responses=("response", lambda x: " | ".join("" if pd.isna(v) else str(int(v)) for v in x)),
        )
    )

    construct_order_map = {construct: index for index, construct in enumerate(construct_order)}
    construct_means_df["construct_order"] = construct_means_df["construct"].map(construct_order_map)
    construct_means_df["person_order"] = construct_means_df["person_id"].map({person: idx for idx, person in enumerate(person_order)})
    construct_means_df = construct_means_df.sort_values(
        ["person_order", "construct_order"],
        kind="stable",
    ).drop(columns=["person_order"]).reset_index(drop=True)

    profile_rows: list[pd.DataFrame] = []
    for person_id, part in construct_means_df.groupby("person_id", sort=False):
        person_df = part.copy()
        person_median = float(person_df["construct_mean"].median())
        person_df["person_median_construct_score"] = person_median
        person_df["distance_from_person_median"] = person_df["construct_mean"] - person_median
        person_df["abs_distance_from_person_median"] = person_df["distance_from_person_median"].abs()
        person_df["survey_rank_desc"] = rank_desc(person_df["construct_mean"])
        person_df["survey_prominence_rank_desc"] = rank_desc(person_df["abs_distance_from_person_median"])
        profile_rows.append(person_df)

    survey_profile_long_df = pd.concat(profile_rows, ignore_index=True)
    survey_profile_long_df["person_order"] = survey_profile_long_df["person_id"].map({person: idx for idx, person in enumerate(person_order)})
    survey_profile_long_df = survey_profile_long_df.sort_values(
        ["person_order", "construct_order"],
        kind="stable",
    ).drop(columns=["person_order"]).reset_index(drop=True)

    survey_profile_wide_df = (
        survey_profile_long_df.pivot(index="person_id", columns="construct", values="abs_distance_from_person_median")
        .reindex(index=person_order, columns=construct_order)
        .reset_index()
    )

    survey_raw_wide_df = (
        survey_profile_long_df.pivot(index="person_id", columns="construct", values="construct_mean")
        .reindex(index=person_order, columns=construct_order)
        .reset_index()
    )

    survey_profile_long_df = survey_profile_long_df.merge(
        survey_raw_wide_df.melt(id_vars="person_id", var_name="construct", value_name="construct_mean_check"),
        on=["person_id", "construct"],
        how="left",
    )
    survey_profile_long_df = survey_profile_long_df.drop(columns=["construct_mean_check"])

    wide_df = survey_raw_wide_df.copy()
    for construct in construct_order:
        wide_df[f"{construct}__prominence"] = survey_profile_wide_df[construct]

    return item_long_df, survey_profile_long_df, wide_df


def write_workbook(
    item_long_df: pd.DataFrame,
    survey_profile_long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        wide_df.to_excel(writer, sheet_name="survey_profiles_wide", index=False)
        survey_profile_long_df.to_excel(writer, sheet_name="survey_profiles_long", index=False)
        item_long_df.to_excel(writer, sheet_name="item_responses_long", index=False)


def main() -> None:
    if not SURVEY_ITEMS_FILE.exists():
        raise FileNotFoundError(f"Missing survey item file: {SURVEY_ITEMS_FILE}")
    if not SURVEY_RESPONSES_FILE.exists():
        raise FileNotFoundError(f"Missing survey response file: {SURVEY_RESPONSES_FILE}")

    items_df, construct_order = load_survey_items()
    response_df, item_ids, person_order = load_survey_responses()
    item_long_df, survey_profile_long_df, wide_df = build_survey_outputs(
        response_df=response_df,
        item_ids=item_ids,
        items_df=items_df,
        construct_order=construct_order,
        person_order=person_order,
    )
    write_workbook(
        item_long_df=item_long_df,
        survey_profile_long_df=survey_profile_long_df,
        wide_df=wide_df,
    )

    print(f"Wrote workbook: {OUTPUT_FILE}")
    print(f"Survey items file: {SURVEY_ITEMS_FILE}")
    print(f"Survey responses file: {SURVEY_RESPONSES_FILE}")
    print(f"Participants: {survey_profile_long_df['person_id'].nunique()}")
    print(f"Construct rows: {len(survey_profile_long_df)}")
    print(f"Item-response rows: {len(item_long_df)}")


if __name__ == "__main__":
    main()
