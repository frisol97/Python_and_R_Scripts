#!/usr/bin/env python3
from __future__ import annotations

import math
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
SEMANTIC_MATRIX_FILE = GENERIC_DATA_DIR / "semantic" / "h1" / "semantic_item_matrix.xlsx"
OUTPUT_FILE = SCRIPT_DIR / "h1a_semantic_distinctiveness.xlsx"


def normalize_text(text: object) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def exact_two_sided_sign_test(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce")
    finite = finite[np.isfinite(finite)]
    positives = int((finite > 0).sum())
    negatives = int((finite < 0).sum())
    n = positives + negatives
    if n == 0:
        return float("nan")
    tail = sum(math.comb(n, k) for k in range(0, min(positives, negatives) + 1)) / (2**n)
    return float(min(1.0, 2.0 * tail))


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


def build_pair_dataframe(items_df: pd.DataFrame, row_ids: list[int], similarity_matrix: np.ndarray) -> pd.DataFrame:
    item_lookup = items_df.set_index("item_id").to_dict(orient="index")
    rows: list[dict[str, object]] = []

    for row_index, item_i in enumerate(row_ids):
        if row_index == 0:
            continue
        for col_index in range(row_index):
            item_j = row_ids[col_index]
            row_i = item_lookup[item_i]
            row_j = item_lookup[item_j]
            same_construct = row_i["construct"] == row_j["construct"]

            rows.append(
                {
                    "item_i": item_i,
                    "item_j": item_j,
                    "construct_i": row_i["construct"],
                    "construct_j": row_j["construct"],
                    "survey_text_i": row_i["survey_text"],
                    "survey_text_j": row_j["survey_text"],
                    "pair_type": "Within-construct" if same_construct else "Between-construct",
                    "semantic_similarity": float(similarity_matrix[row_index, col_index]),
                }
            )

    return pd.DataFrame(rows)


def compute_overall_similarity(pair_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pair_type in ["Between-construct", "Within-construct"]:
        subset = pair_df.loc[pair_df["pair_type"] == pair_type, "semantic_similarity"].dropna()
        rows.append(
            {
                "pair_type": pair_type,
                "n_pairs": int(len(subset)),
                "mean_similarity": float(subset.mean()),
                "sd_similarity": float(subset.std(ddof=1)),
                "min_similarity": float(subset.min()),
                "max_similarity": float(subset.max()),
            }
        )
    return pd.DataFrame(rows)


def compute_overall_pair_tests(pair_df: pd.DataFrame) -> pd.DataFrame:
    within_values = pair_df.loc[pair_df["pair_type"] == "Within-construct", "semantic_similarity"].dropna().to_numpy()
    between_values = pair_df.loc[pair_df["pair_type"] == "Between-construct", "semantic_similarity"].dropna().to_numpy()

    pooled_out = stats.ttest_ind(within_values, between_values, equal_var=True)
    welch_out = stats.ttest_ind(within_values, between_values, equal_var=False)
    pooled_ci = stats.t.interval(
        confidence=0.95,
        df=len(within_values) + len(between_values) - 2,
        loc=float(np.mean(within_values) - np.mean(between_values)),
        scale=math.sqrt(
            (((len(within_values) - 1) * np.var(within_values, ddof=1)) + ((len(between_values) - 1) * np.var(between_values, ddof=1)))
            / (len(within_values) + len(between_values) - 2)
            * (1 / len(within_values) + 1 / len(between_values))
        ),
    )
    welch_df_num = (np.var(within_values, ddof=1) / len(within_values) + np.var(between_values, ddof=1) / len(between_values)) ** 2
    welch_df_den = (
        (np.var(within_values, ddof=1) / len(within_values)) ** 2 / (len(within_values) - 1)
        + (np.var(between_values, ddof=1) / len(between_values)) ** 2 / (len(between_values) - 1)
    )
    welch_df = welch_df_num / welch_df_den
    welch_se = math.sqrt(np.var(within_values, ddof=1) / len(within_values) + np.var(between_values, ddof=1) / len(between_values))
    welch_mean_diff = float(np.mean(within_values) - np.mean(between_values))
    welch_ci = stats.t.interval(confidence=0.95, df=welch_df, loc=welch_mean_diff, scale=welch_se)

    pooled_sd = math.sqrt(
        (((len(within_values) - 1) * np.var(within_values, ddof=1)) + ((len(between_values) - 1) * np.var(between_values, ddof=1)))
        / (len(within_values) + len(between_values) - 2)
    )
    cohens_d = float((np.mean(within_values) - np.mean(between_values)) / pooled_sd)

    return pd.DataFrame(
        [
            {
                "test": "pooled_t_test",
                "n_within": int(len(within_values)),
                "n_between": int(len(between_values)),
                "within_mean": float(np.mean(within_values)),
                "between_mean": float(np.mean(between_values)),
                "mean_difference": float(np.mean(within_values) - np.mean(between_values)),
                "t_statistic": float(pooled_out.statistic),
                "df": float(len(within_values) + len(between_values) - 2),
                "p_value": float(pooled_out.pvalue),
                "ci_lower": float(pooled_ci[0]),
                "ci_upper": float(pooled_ci[1]),
                "cohens_d": cohens_d,
            },
            {
                "test": "welch_t_test",
                "n_within": int(len(within_values)),
                "n_between": int(len(between_values)),
                "within_mean": float(np.mean(within_values)),
                "between_mean": float(np.mean(between_values)),
                "mean_difference": welch_mean_diff,
                "t_statistic": float(welch_out.statistic),
                "df": float(welch_df),
                "p_value": float(welch_out.pvalue),
                "ci_lower": float(welch_ci[0]),
                "ci_upper": float(welch_ci[1]),
                "cohens_d": cohens_d,
            },
        ]
    )


def compute_construct_distinctiveness(items_df: pd.DataFrame, pair_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for construct in items_df["construct"].drop_duplicates().tolist():
        within_df = pair_df.loc[
            (pair_df["pair_type"] == "Within-construct") & (pair_df["construct_i"] == construct)
        ].copy()
        between_df = pair_df.loc[
            (pair_df["pair_type"] == "Between-construct")
            & ((pair_df["construct_i"] == construct) | (pair_df["construct_j"] == construct))
        ].copy()
        within_mean = float(within_df["semantic_similarity"].mean())
        between_mean = float(between_df["semantic_similarity"].mean())
        rows.append(
            {
                "construct": construct,
                "n_items": int((items_df["construct"] == construct).sum()),
                "within_mean": within_mean,
                "between_mean": between_mean,
                "difference": within_mean - between_mean,
                "within_mean_4dp": round(within_mean, 4),
                "between_mean_4dp": round(between_mean, 4),
                "difference_4dp": round(round(within_mean, 4) - round(between_mean, 4), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("difference", ascending=False, kind="stable").reset_index(drop=True)


def compute_distinctiveness_tests(distinctiveness_df: pd.DataFrame) -> pd.DataFrame:
    differences = distinctiveness_df["difference"].dropna().to_numpy(dtype=float)
    t_out = stats.ttest_1samp(differences, popmean=0.0)
    ci = stats.t.interval(
        confidence=0.95,
        df=len(differences) - 1,
        loc=float(np.mean(differences)),
        scale=float(stats.sem(differences)),
    )
    sd = float(np.std(differences, ddof=1))
    return pd.DataFrame(
        [
            {
                "n_constructs": int(len(differences)),
                "mean_difference": float(np.mean(differences)),
                "sd_difference": sd,
                "t_statistic": float(t_out.statistic),
                "df": int(len(differences) - 1),
                "t_test_p_value": float(t_out.pvalue),
                "ci_lower": float(ci[0]),
                "ci_upper": float(ci[1]),
                "cohens_d_one_sample": float(np.mean(differences) / sd) if sd > 0 else np.nan,
                "n_positive": int((differences > 0).sum()),
                "n_negative": int((differences < 0).sum()),
                "n_zero": int((differences == 0).sum()),
                "sign_test_p_value": exact_two_sided_sign_test(pd.Series(differences)),
            }
        ]
    )


def write_workbook(
    pair_df: pd.DataFrame,
    overall_df: pd.DataFrame,
    overall_pair_tests_df: pd.DataFrame,
    distinctiveness_df: pd.DataFrame,
    distinctiveness_tests_df: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        overall_df.to_excel(writer, sheet_name="overall_similarity", index=False)
        overall_pair_tests_df.to_excel(writer, sheet_name="overall_pair_tests", index=False)
        distinctiveness_df.to_excel(writer, sheet_name="distinctiveness", index=False)
        distinctiveness_tests_df.to_excel(writer, sheet_name="distinctiveness_tests", index=False)
        pair_df.to_excel(writer, sheet_name="item_pairs", index=False)


def main() -> None:
    if not SURVEY_ITEMS_FILE.exists():
        raise FileNotFoundError(f"Missing survey item file: {SURVEY_ITEMS_FILE}")
    if not SEMANTIC_MATRIX_FILE.exists():
        raise FileNotFoundError(f"Missing semantic matrix file: {SEMANTIC_MATRIX_FILE}")

    items_df = load_items()
    row_ids, similarity_matrix = load_similarity_matrix()
    pair_df = build_pair_dataframe(items_df, row_ids, similarity_matrix)
    overall_df = compute_overall_similarity(pair_df)
    overall_pair_tests_df = compute_overall_pair_tests(pair_df)
    distinctiveness_df = compute_construct_distinctiveness(items_df, pair_df)
    distinctiveness_tests_df = compute_distinctiveness_tests(distinctiveness_df)
    write_workbook(pair_df, overall_df, overall_pair_tests_df, distinctiveness_df, distinctiveness_tests_df)

    print(f"Wrote workbook: {OUTPUT_FILE}")
    print(f"Survey items file: {SURVEY_ITEMS_FILE}")
    print(f"Semantic matrix file: {SEMANTIC_MATRIX_FILE}")
    print(f"Item pairs: {len(pair_df)}")
    print(f"Constructs: {len(distinctiveness_df)}")


if __name__ == "__main__":
    main()
