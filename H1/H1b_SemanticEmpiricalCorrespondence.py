#!/usr/bin/env python3
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
GENERIC_DATA_DIR = ROOT_DIR / "data"

SURVEY_ITEMS_FILE = GENERIC_DATA_DIR / "survey" / "survey_items.xlsx"
SURVEY_RESPONSES_FILE = GENERIC_DATA_DIR / "survey" / "survey_responses.xlsx"
SEMANTIC_MATRIX_FILE = GENERIC_DATA_DIR / "semantic" / "h1" / "semantic_item_matrix.xlsx"
OUTPUT_FILE = SCRIPT_DIR / "h1b_semantic_empirical_correspondence.xlsx"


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


def load_items() -> pd.DataFrame:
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
    return items_df.sort_values("item_id", kind="stable").reset_index(drop=True)


def load_similarity_matrix() -> tuple[list[int], np.ndarray]:
    workbook = pd.ExcelFile(SEMANTIC_MATRIX_FILE)
    sheet_name = "1) Cosine matrix" if "1) Cosine matrix" in workbook.sheet_names else workbook.sheet_names[0]
    raw_df = pd.read_excel(SEMANTIC_MATRIX_FILE, sheet_name=sheet_name).copy()
    if "item_id" not in raw_df.columns:
        raise ValueError(f"Could not find 'item_id' column in {SEMANTIC_MATRIX_FILE.name} sheet {sheet_name}")

    row_ids = pd.to_numeric(raw_df["item_id"], errors="coerce").dropna().astype(int).tolist()
    matrix_df = raw_df.drop(columns=["item_id"]).copy()
    matrix_df.columns = [int(column) for column in matrix_df.columns]
    matrix = matrix_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Cosine matrix must be square. Got shape {matrix.shape[0]} x {matrix.shape[1]}.")

    return row_ids, matrix


def load_responses(row_ids: list[int]) -> pd.DataFrame:
    sheet_name = find_survey_sheet(SURVEY_RESPONSES_FILE)
    df = pd.read_excel(SURVEY_RESPONSES_FILE, sheet_name=sheet_name).copy()
    item_columns = [column for column in df.columns if parse_item_id(column) in row_ids]
    rename_map = {column: str(parse_item_id(column)) for column in item_columns}
    response_df = df[item_columns].rename(columns=rename_map).copy()
    for column in response_df.columns:
        response_df[column] = pd.to_numeric(response_df[column], errors="coerce")
    return response_df


def build_pair_dataframe(
    items_df: pd.DataFrame,
    row_ids: list[int],
    similarity_matrix: np.ndarray,
    response_df: pd.DataFrame,
) -> pd.DataFrame:
    item_lookup = items_df.set_index("item_id").to_dict(orient="index")
    empirical_corr = response_df.corr(method="pearson")
    rows: list[dict[str, object]] = []

    for row_index, item_i in enumerate(row_ids):
        if row_index == 0:
            continue
        for col_index in range(row_index):
            item_j = row_ids[col_index]
            row_i = item_lookup[item_i]
            row_j = item_lookup[item_j]
            empirical = float(empirical_corr.loc[str(item_i), str(item_j)])
            semantic = float(similarity_matrix[row_index, col_index])
            sign_corrected = -semantic if np.isfinite(empirical) and empirical < 0 else semantic
            rows.append(
                {
                    "item_i": item_i,
                    "item_j": item_j,
                    "construct_i": row_i["construct"],
                    "construct_j": row_j["construct"],
                    "survey_text_i": row_i["survey_text"],
                    "survey_text_j": row_j["survey_text"],
                    "semantic_similarity": semantic,
                    "empirical_correlation": empirical,
                    "semantic_similarity_sign_corrected": sign_corrected,
                    "empirical_correlation_negative": int(np.isfinite(empirical) and empirical < 0),
                }
            )

    return pd.DataFrame(rows)


def compute_convergence(pair_df: pd.DataFrame) -> pd.DataFrame:
    baseline_df = pair_df.loc[
        pair_df["semantic_similarity"].notna() & pair_df["empirical_correlation"].notna()
    ].copy()
    corrected_df = pair_df.loc[
        pair_df["semantic_similarity_sign_corrected"].notna() & pair_df["empirical_correlation"].notna()
    ].copy()

    baseline_r = stats.pearsonr(
        baseline_df["semantic_similarity"].to_numpy(dtype=float),
        baseline_df["empirical_correlation"].to_numpy(dtype=float),
    )
    corrected_r = stats.pearsonr(
        corrected_df["semantic_similarity_sign_corrected"].to_numpy(dtype=float),
        corrected_df["empirical_correlation"].to_numpy(dtype=float),
    )

    return pd.DataFrame(
        [
            {
                "model": "Baseline model",
                "sign_correction": "No",
                "n_item_pairs": int(len(baseline_df)),
                "n_negative_empirical_pairs": int(pair_df["empirical_correlation_negative"].sum()),
                "r": float(baseline_r.statistic),
                "r_squared": float(baseline_r.statistic**2),
                "p_value": float(baseline_r.pvalue),
            },
            {
                "model": "Sign-corrected model",
                "sign_correction": "Yes",
                "n_item_pairs": int(len(corrected_df)),
                "n_negative_empirical_pairs": int(pair_df["empirical_correlation_negative"].sum()),
                "r": float(corrected_r.statistic),
                "r_squared": float(corrected_r.statistic**2),
                "p_value": float(corrected_r.pvalue),
            },
        ]
    )


def write_workbook(pair_df: pd.DataFrame, convergence_df: pd.DataFrame) -> None:
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        convergence_df.to_excel(writer, sheet_name="convergence", index=False)
        pair_df.to_excel(writer, sheet_name="item_pairs", index=False)


def main() -> None:
    if not SURVEY_ITEMS_FILE.exists():
        raise FileNotFoundError(f"Missing survey item file: {SURVEY_ITEMS_FILE}")
    if not SURVEY_RESPONSES_FILE.exists():
        raise FileNotFoundError(f"Missing survey response file: {SURVEY_RESPONSES_FILE}")
    if not SEMANTIC_MATRIX_FILE.exists():
        raise FileNotFoundError(f"Missing semantic matrix file: {SEMANTIC_MATRIX_FILE}")

    items_df = load_items()
    row_ids, similarity_matrix = load_similarity_matrix()
    response_df = load_responses(row_ids)
    pair_df = build_pair_dataframe(items_df, row_ids, similarity_matrix, response_df)
    convergence_df = compute_convergence(pair_df)
    write_workbook(pair_df, convergence_df)

    print(f"Wrote workbook: {OUTPUT_FILE}")
    print(f"Survey items file: {SURVEY_ITEMS_FILE}")
    print(f"Survey responses file: {SURVEY_RESPONSES_FILE}")
    print(f"Semantic matrix file: {SEMANTIC_MATRIX_FILE}")
    print(f"Item pairs: {len(pair_df)}")
    print(f"Negative empirical pairs: {int(pair_df['empirical_correlation_negative'].sum())}")


if __name__ == "__main__":
    main()
