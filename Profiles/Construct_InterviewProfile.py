#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_VOYAGE_MODEL = "voyage-multilingual-2"
BATCH_SIZE = 128
TAU = 0.60
MIN_UNIT_WORDS = 20
MIN_UNIT_SENTENCES = 2

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
GENERIC_DATA_DIR = ROOT_DIR / "data"
ENV_FILE = ROOT_DIR / ".env"
PARTICIPANT_LOOKUP_FILE = GENERIC_DATA_DIR / "links" / "participant_lookup.csv"
RAW_TRANSCRIPT_DIR = GENERIC_DATA_DIR / "interview" / "transcripts"
SURVEY_ITEMS_FILE = GENERIC_DATA_DIR / "survey" / "survey_items.xlsx"
SURVEY_RESPONSES_FILE = GENERIC_DATA_DIR / "survey" / "survey_responses.xlsx"
SURVEY_SENTENCE_FILE = GENERIC_DATA_DIR / "survey" / "survey_response_sentences.xlsx"
OUTPUT_FILE = SCRIPT_DIR / "interview_profile.xlsx"

TOKEN_PATTERN = re.compile(r"[A-Za-zÆØÅæøå]+(?:-[A-Za-zÆØÅæøå]+)?", re.UNICODE)


def normalize_text(text: object) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_voyage_client() -> tuple[object, str]:
    try:
        import voyageai
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "voyageai is required. Install it with: python3 -m pip install voyageai"
        ) from exc

    load_env_file(ENV_FILE)
    api_key = os.environ.get("VOYAGE_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(f"Missing VOYAGE_API_KEY in {ENV_FILE} or the shell environment.")

    model_name = os.environ.get("VOYAGE_MODEL", DEFAULT_VOYAGE_MODEL).strip() or DEFAULT_VOYAGE_MODEL
    client = voyageai.Client(api_key=api_key)
    return client, model_name


def encode_texts(client: object, texts: list[str], model_name: str) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=float)

    embeddings: list[list[float]] = []
    total_batches = math.ceil(len(texts) / BATCH_SIZE)
    for batch_index, start in enumerate(range(0, len(texts), BATCH_SIZE), start=1):
        batch = texts[start : start + BATCH_SIZE]
        print(f"Embedding batch {batch_index}/{total_batches} with {model_name}...")
        result = client.embed(
            batch,
            model=model_name,
            input_type="document",
            output_dtype="float",
        )
        embeddings.extend(result.embeddings)
    return np.asarray(embeddings, dtype=np.float32)


def normalize_sheet_key(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"^transcription_", "", stem)
    match = re.match(r"^(\d+)_\d{2}\.\d{2}\.\d{2}_(.+)$", stem)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    match = re.match(r"^(\d+)([A-Za-zÆØÅæøå].*)$", stem)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return stem


def parse_transcription(filepath: Path) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    for raw_line in filepath.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("[") and "Automatisk tekstet" in stripped:
            continue
        if stripped.startswith("I:"):
            turns.append(("I", stripped[2:].strip()))
        elif stripped.startswith("D:"):
            turns.append(("D", stripped[2:].strip()))
        elif turns:
            speaker, text = turns[-1]
            turns[-1] = (speaker, f"{text} {stripped}".strip())

    rows: list[tuple[str, str]] = []
    index = 0
    while index < len(turns):
        speaker, text = turns[index]
        if speaker == "I":
            question = normalize_text(text)
            answer = ""
            if index + 1 < len(turns) and turns[index + 1][0] == "D":
                answer = normalize_text(turns[index + 1][1])
                index += 2
            else:
                index += 1
            rows.append((question, answer))
        else:
            rows.append(("", normalize_text(text)))
            index += 1
    return rows


def split_sentences(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()] or [text]


def build_sentence_rows() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    participant_lookup = load_participant_lookup()
    transcript_to_participant = {}
    if not participant_lookup.empty:
        transcript_to_participant = dict(
            zip(participant_lookup["transcript_id"], participant_lookup["participant_id"])
        )

    for path in sorted(RAW_TRANSCRIPT_DIR.glob("*.txt")):
        transcript_id = normalize_sheet_key(path.name)
        person_id = transcript_to_participant.get(transcript_id, transcript_id)
        qa_rows = parse_transcription(path)

        answer_counter = 0
        sentence_in_person = 0
        for question, answer in qa_rows:
            if not answer:
                continue
            answer_counter += 1
            for sentence_nr, sentence in enumerate(split_sentences(answer), start=1):
                sentence_in_person += 1
                rows.append(
                    {
                        "person_id": person_id,
                        "transcript_id": transcript_id,
                        "answer_nr": answer_counter,
                        "sentence_nr": sentence_nr,
                        "sentence_in_person": sentence_in_person,
                        "question": normalize_text(question),
                        "sentence": normalize_text(sentence),
                        "source_file": path.name,
                    }
                )

    if not rows:
        raise FileNotFoundError(f"No transcript files found in {RAW_TRANSCRIPT_DIR}")

    return pd.DataFrame(rows).sort_values(
        ["person_id", "sentence_in_person"],
        kind="stable",
    ).reset_index(drop=True)


def tokenize_words(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(normalize_text(text))


def count_words(text: str) -> int:
    return len(tokenize_words(text))


def compute_sequential_cosines(embeddings: np.ndarray) -> list[float]:
    if len(embeddings) <= 1:
        return []
    numerators = np.sum(embeddings[:-1] * embeddings[1:], axis=1)
    norms = np.linalg.norm(embeddings, axis=1)
    denominators = norms[:-1] * norms[1:]
    sims = np.divide(
        numerators,
        denominators,
        out=np.zeros_like(numerators, dtype=float),
        where=denominators > 0,
    )
    return sims.tolist()


def segment_into_units(
    sentences: list[str],
    sentence_embeddings: np.ndarray,
    tau: float,
    min_words: int,
    min_sentences: int,
) -> tuple[list[list[int]], list[float]]:
    if not sentences:
        return [], []
    if len(sentences) == 1:
        return [[0]], []

    seq_sims = compute_sequential_cosines(sentence_embeddings)
    breakpoints = [index + 1 for index, sim in enumerate(seq_sims) if sim < tau]

    units: list[list[int]] = []
    start = 0
    for stop in breakpoints + [len(sentences)]:
        units.append(list(range(start, stop)))
        start = stop

    merged_units: list[list[int]] = []
    buffer: list[int] = []
    for unit in units:
        buffer.extend(unit)
        word_count = sum(count_words(sentences[index]) for index in buffer)
        if word_count >= min_words and len(buffer) >= min_sentences:
            merged_units.append(buffer)
            buffer = []

    if buffer:
        if merged_units:
            merged_units[-1].extend(buffer)
        else:
            merged_units.append(buffer)

    return merged_units, seq_sims


def build_meaning_units(
    client: object,
    model_name: str,
    sentence_df: pd.DataFrame,
    person_order: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, object]] = []
    unit_vectors: list[np.ndarray] = []

    for person_id in person_order:
        person_sentences_df = sentence_df.loc[sentence_df["person_id"] == person_id].copy()
        person_sentences_df = person_sentences_df.sort_values("sentence_in_person", kind="stable").reset_index(drop=True)
        sentences = person_sentences_df["sentence"].tolist()
        if not sentences:
            continue

        sentence_embeddings = encode_texts(client, sentences, model_name=model_name)
        unit_indices, _ = segment_into_units(
            sentences=sentences,
            sentence_embeddings=sentence_embeddings,
            tau=TAU,
            min_words=MIN_UNIT_WORDS,
            min_sentences=MIN_UNIT_SENTENCES,
        )
        if not unit_indices:
            unit_indices = [list(range(len(sentences)))]

        for unit_index, indices in enumerate(unit_indices):
            unit_slice = person_sentences_df.iloc[indices].copy()
            unit_text = normalize_text(" ".join(unit_slice["sentence"].tolist()))
            unit_vector = sentence_embeddings[indices].mean(axis=0)
            unit_vectors.append(unit_vector)
            rows.append(
                {
                    "person_id": person_id,
                    "unit_index": unit_index,
                    "tau": TAU,
                    "sentence_start_in_person": int(unit_slice["sentence_in_person"].iloc[0]),
                    "sentence_end_in_person": int(unit_slice["sentence_in_person"].iloc[-1]),
                    "answer_start": int(unit_slice["answer_nr"].iloc[0]),
                    "answer_end": int(unit_slice["answer_nr"].iloc[-1]),
                    "n_sentences": int(len(unit_slice)),
                    "n_words": int(sum(count_words(text) for text in unit_slice["sentence"].tolist())),
                    "unit_text": unit_text,
                }
            )

    meaning_units_df = pd.DataFrame(rows).sort_values(
        ["person_id", "unit_index"],
        kind="stable",
    ).reset_index(drop=True)
    unit_embedding_matrix = np.vstack(unit_vectors) if unit_vectors else np.empty((0, 0), dtype=np.float32)
    return meaning_units_df, unit_embedding_matrix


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


def load_participant_lookup() -> pd.DataFrame:
    if not PARTICIPANT_LOOKUP_FILE.exists():
        return pd.DataFrame(columns=["transcript_id", "participant_id"])

    if PARTICIPANT_LOOKUP_FILE.suffix.lower() == ".csv":
        df = pd.read_csv(PARTICIPANT_LOOKUP_FILE).copy()
    else:
        df = pd.read_excel(PARTICIPANT_LOOKUP_FILE).copy()

    required = {"transcript_id", "participant_id"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"Missing required columns in {PARTICIPANT_LOOKUP_FILE.name}: {', '.join(missing)}"
        )

    df["transcript_id"] = df["transcript_id"].map(normalize_text)
    df["participant_id"] = df["participant_id"].map(normalize_text)
    if "submission_id" in df.columns:
        df["submission_id"] = pd.to_numeric(df["submission_id"], errors="coerce").astype("Int64")

    return df.dropna(subset=["transcript_id", "participant_id"]).copy()


def load_submission_lookup() -> pd.DataFrame:
    sheet_name = find_survey_sheet(SURVEY_RESPONSES_FILE)
    preview = pd.read_excel(SURVEY_RESPONSES_FILE, sheet_name=sheet_name, nrows=5)
    participant_col = find_first_column(
        [str(column) for column in preview.columns],
        ["participant_id", "person_id", "respondent_id", "navn", "name"],
    )
    if participant_col is None:
        raise ValueError(f"Could not identify a participant column in {SURVEY_RESPONSES_FILE.name}")

    usecols = ["submission_id", participant_col]
    df = pd.read_excel(SURVEY_RESPONSES_FILE, sheet_name=sheet_name, usecols=usecols).copy()
    df["submission_id"] = pd.to_numeric(df["submission_id"], errors="coerce").astype("Int64")
    df["person_id"] = df[participant_col].map(normalize_text)
    df = df.dropna(subset=["submission_id", "person_id"]).copy()
    return df[["submission_id", "person_id"]]


def load_construct_order() -> list[str]:
    items_df = pd.read_excel(SURVEY_ITEMS_FILE).copy()
    items_df["construct"] = items_df["construct"].map(normalize_text)
    return items_df["construct"].drop_duplicates().tolist()


def load_survey_item_units(person_order: list[str], construct_order: list[str]) -> pd.DataFrame:
    lookup_df = load_submission_lookup()
    construct_order_map = {construct: index for index, construct in enumerate(construct_order)}
    workbook = pd.ExcelFile(SURVEY_SENTENCE_FILE)
    rows: list[dict[str, object]] = []

    for sheet_name in workbook.sheet_names:
        df = pd.read_excel(SURVEY_SENTENCE_FILE, sheet_name=sheet_name).copy()
        required_columns = {
            "submission_id",
            "item_id",
            "construct",
            "survey_text",
            "response_value",
            "sentence_id",
            "sentence_text",
        }
        missing = sorted(required_columns - set(df.columns))
        if missing:
            raise ValueError(f"Missing required columns in {SURVEY_SENTENCE_FILE.name} sheet {sheet_name}: {', '.join(missing)}")

        df["submission_id"] = pd.to_numeric(df["submission_id"], errors="coerce").astype("Int64")
        valid_ids = df["submission_id"].dropna()
        if valid_ids.empty:
            continue
        submission_id = int(valid_ids.iloc[0])
        person_match = lookup_df.loc[lookup_df["submission_id"] == submission_id]
        if person_match.empty:
            continue
        person_id = normalize_text(person_match.iloc[0]["person_id"])

        df["item_id"] = pd.to_numeric(df["item_id"], errors="coerce")
        df["response_value"] = pd.to_numeric(df["response_value"], errors="coerce")
        for column in ["construct", "survey_text", "sentence_id", "sentence_text"]:
            df[column] = df[column].map(normalize_text)
        df = df.dropna(subset=["item_id", "construct", "sentence_text"]).copy()
        df["item_id"] = df["item_id"].astype(int)
        df["construct_order"] = df["construct"].map(construct_order_map)
        df = df.sort_values(["construct_order", "item_id"], kind="stable")

        for row in df.itertuples(index=False):
            rows.append(
                {
                    "person_id": person_id,
                    "submission_id": submission_id,
                    "item_id": int(row.item_id),
                    "construct": row.construct,
                    "construct_order": int(row.construct_order),
                    "response_value": row.response_value,
                    "sentence_id": row.sentence_id,
                    "sentence_text": row.sentence_text,
                }
            )

    survey_df = pd.DataFrame(rows)
    survey_df["person_order"] = survey_df["person_id"].map({person: idx for idx, person in enumerate(person_order)})
    return survey_df.sort_values(
        ["person_order", "construct_order", "item_id"],
        kind="stable",
    ).drop(columns=["person_order"]).reset_index(drop=True)


def build_item_long_df(
    client: object,
    model_name: str,
    survey_items_df: pd.DataFrame,
    meaning_units_df: pd.DataFrame,
    unit_embeddings: np.ndarray,
) -> pd.DataFrame:
    survey_texts = survey_items_df["sentence_text"].tolist()
    survey_embeddings = encode_texts(client, survey_texts, model_name=model_name)

    survey_df = survey_items_df.reset_index(drop=True).copy()
    unit_df = meaning_units_df.reset_index(drop=True).copy()
    survey_person_groups = survey_df.groupby("person_id").indices
    unit_person_groups = unit_df.groupby("person_id").indices

    rows: list[dict[str, object]] = []
    for person_id in sorted(set(survey_person_groups) & set(unit_person_groups)):
        survey_idx = list(survey_person_groups[person_id])
        unit_idx = list(unit_person_groups[person_id])
        survey_part = survey_df.iloc[survey_idx].reset_index(drop=True)
        unit_part = unit_df.iloc[unit_idx].reset_index(drop=True)
        survey_part_emb = survey_embeddings[survey_idx]
        unit_part_emb = unit_embeddings[unit_idx]
        matrix = cosine_similarity(survey_part_emb, unit_part_emb)

        for i, survey_row in survey_part.iterrows():
            cosines = matrix[i]
            for j, unit_row in unit_part.iterrows():
                cosine = float(cosines[j])
                rows.append(
                    {
                        "person_id": person_id,
                        "construct": survey_row["construct"],
                        "construct_order": int(survey_row["construct_order"]),
                        "item_id": int(survey_row["item_id"]),
                        "sentence_id": survey_row["sentence_id"],
                        "interview_unit_index": int(unit_row["unit_index"]),
                        "cosine_similarity": cosine,
                        "over_060": int(cosine >= TAU),
                    }
                )

    return pd.DataFrame(rows).sort_values(
        ["person_id", "construct_order", "item_id", "interview_unit_index"],
        kind="stable",
    ).reset_index(drop=True)


def build_interview_profiles(
    item_long_df: pd.DataFrame,
    meaning_units_df: pd.DataFrame,
    person_order: list[str],
    construct_order: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_units_df = (
        meaning_units_df.groupby("person_id", as_index=False)
        .agg(n_meaning_units=("unit_index", "count"))
        .sort_values("person_id", kind="stable")
    )

    construct_hits_df = (
        item_long_df.groupby(["person_id", "construct", "interview_unit_index"], as_index=False)["over_060"]
        .max()
    )
    construct_counts_df = (
        construct_hits_df.groupby(["person_id", "construct"], as_index=False)["over_060"]
        .sum()
        .rename(columns={"over_060": "n_meaning_units_with_construct_hit_over_060"})
    )

    base_rows = [
        {"person_id": person_id, "construct": construct, "construct_order": idx}
        for person_id in person_order
        for idx, construct in enumerate(construct_order)
    ]
    profile_long_df = pd.DataFrame(base_rows)
    profile_long_df = profile_long_df.merge(n_units_df, on="person_id", how="left")
    profile_long_df = profile_long_df.merge(construct_counts_df, on=["person_id", "construct"], how="left")
    profile_long_df["n_meaning_units_with_construct_hit_over_060"] = (
        profile_long_df["n_meaning_units_with_construct_hit_over_060"].fillna(0).astype(int)
    )
    profile_long_df["share_meaning_units_with_construct_hit_over_060"] = (
        profile_long_df["n_meaning_units_with_construct_hit_over_060"] / profile_long_df["n_meaning_units"]
    )
    profile_long_df["is_present_in_interview"] = (
        profile_long_df["n_meaning_units_with_construct_hit_over_060"] > 0
    ).astype(int)

    profile_long_df["person_order"] = profile_long_df["person_id"].map({person: idx for idx, person in enumerate(person_order)})
    profile_long_df = profile_long_df.sort_values(
        ["person_order", "construct_order"],
        kind="stable",
    ).drop(columns=["person_order"]).reset_index(drop=True)

    profile_wide_df = (
        profile_long_df.pivot(
            index="person_id",
            columns="construct",
            values="n_meaning_units_with_construct_hit_over_060",
        )
        .reindex(index=person_order, columns=construct_order)
        .reset_index()
    )

    return profile_long_df, profile_wide_df


def write_workbook(
    sentence_df: pd.DataFrame,
    meaning_units_df: pd.DataFrame,
    profile_long_df: pd.DataFrame,
    profile_wide_df: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        profile_wide_df.to_excel(writer, sheet_name="interview_profiles_wide", index=False)
        profile_long_df.to_excel(writer, sheet_name="interview_profiles_long", index=False)
        meaning_units_df.to_excel(writer, sheet_name="meaning_units", index=False)
        sentence_df.to_excel(writer, sheet_name="sentences", index=False)


def main() -> None:
    if not RAW_TRANSCRIPT_DIR.exists():
        raise FileNotFoundError(f"Missing transcript directory: {RAW_TRANSCRIPT_DIR}")
    if not SURVEY_ITEMS_FILE.exists():
        raise FileNotFoundError(f"Missing survey item file: {SURVEY_ITEMS_FILE}")
    if not SURVEY_RESPONSES_FILE.exists():
        raise FileNotFoundError(f"Missing survey response file: {SURVEY_RESPONSES_FILE}")
    if not SURVEY_SENTENCE_FILE.exists():
        raise FileNotFoundError(f"Missing survey sentence file: {SURVEY_SENTENCE_FILE}")

    sentence_df = build_sentence_rows()
    person_order = sentence_df["person_id"].drop_duplicates().tolist()
    construct_order = load_construct_order()

    client, model_name = build_voyage_client()
    print(f"Using Voyage model: {model_name}")
    print(f"Transcript directory: {RAW_TRANSCRIPT_DIR}")
    print(f"Survey items file: {SURVEY_ITEMS_FILE}")
    print(f"Survey responses file: {SURVEY_RESPONSES_FILE}")
    print(f"Survey response sentences file: {SURVEY_SENTENCE_FILE}")
    if PARTICIPANT_LOOKUP_FILE.exists():
        print(f"Participant lookup file: {PARTICIPANT_LOOKUP_FILE}")

    meaning_units_df, unit_embeddings = build_meaning_units(
        client=client,
        model_name=model_name,
        sentence_df=sentence_df,
        person_order=person_order,
    )
    survey_items_df = load_survey_item_units(person_order=person_order, construct_order=construct_order)
    item_long_df = build_item_long_df(
        client=client,
        model_name=model_name,
        survey_items_df=survey_items_df,
        meaning_units_df=meaning_units_df,
        unit_embeddings=unit_embeddings,
    )
    profile_long_df, profile_wide_df = build_interview_profiles(
        item_long_df=item_long_df,
        meaning_units_df=meaning_units_df,
        person_order=person_order,
        construct_order=construct_order,
    )

    write_workbook(
        sentence_df=sentence_df,
        meaning_units_df=meaning_units_df,
        profile_long_df=profile_long_df,
        profile_wide_df=profile_wide_df,
    )

    print(f"Wrote workbook: {OUTPUT_FILE}")
    print(f"Participants: {profile_wide_df['person_id'].nunique()}")
    print(f"Meaning units: {len(meaning_units_df)}")
    print(f"Profile rows: {len(profile_long_df)}")


if __name__ == "__main__":
    main()
