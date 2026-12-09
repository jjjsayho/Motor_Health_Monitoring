import os
import sqlite3
from pathlib import Path
from contextlib import closing

import pandas as pd


OUTPUT_DIR = Path("local_data/full_2p2kw")
OUTPUT_PATH = OUTPUT_DIR / "full_manifest.csv"


# 1. 기존 SQLite 검증 결과 읽기
db_path = Path(os.environ["AUDIT_DB"]).resolve()

with closing(sqlite3.connect(
    db_path.as_uri() + "?mode=ro", uri=True
)) as conn:

    df = pd.read_sql_query("""
        SELECT split, path, equipment, sensor,
               label, rpm, kw, rated_current,
               record_date, timestamp,
               candidate, fixed_format,
               file_sha256, signal_hash,
               json_array_length(
                   detail_json,
                   '$.waveform.constant_channels'
               ) AS constant_channel_count
        FROM records
    """, conn)


# 2. 기존 추정 회차 정보 결합
sessions = pd.read_csv(
    OUTPUT_DIR / "session_reference.csv",
    dtype={"path": str, "split": str}
)

df = df.merge(
    sessions,
    on=["split", "path"],
    how="left",
    validate="one_to_one"
)

assert len(df) == 343744
assert not df.isna().any().any()
assert not df.duplicated(["split", "path"]).any()
assert df["constant_channel_count"].ge(0).all()

assert df["split"].value_counts().to_dict() == {
    "Training": 305534,
    "Validation": 38210
}


# 3. 정상/고장 이진 라벨 생성
valid_labels = {
    "normal",
    "bearing",
    "imbalance",
    "loose_belt",
    "misalignment"
}

assert set(df["label"]) == valid_labels

df["binary_label"] = (
    df["label"] != "normal"
).astype(int)


# 4. S001 별도 검증 장비 식별
df["is_separate"] = (
    df["equipment"].eq("L-EF-04")
    & df["rpm"].eq(1730)
    & df["kw"].eq(2.2)
    & df["rated_current"].eq(8.2)
)

assert df["is_separate"].sum() == 20812

assert df.loc[
    df["is_separate"], "sensor"
].nunique() == 1


# 5. 동일 파형 그룹의 메타데이터 충돌 확인
conflict_columns = [
    "equipment", "sensor", "label",
    "rpm", "kw", "rated_current"
]

conflict_table = df.groupby(
    "signal_hash"
)[conflict_columns].nunique()

conflict_hashes = conflict_table.index[
    conflict_table.gt(1).any(axis=1)
]

df["hash_conflict"] = df["signal_hash"].isin(
    conflict_hashes
)


# 6. 품질 조건 적용
df["exclusion_reason"] = "kept"

invalid_format = (
    df["candidate"].ne(1)
    | df["fixed_format"].ne(1)
)

df.loc[
    invalid_format,
    "exclusion_reason"
] = "invalid_format"

df.loc[
    df["constant_channel_count"].gt(0),
    "exclusion_reason"
] = "constant_channel"

df.loc[
    df["hash_conflict"],
    "exclusion_reason"
] = "hash_conflict"

df["quality_ok"] = (
    df["exclusion_reason"].eq("kept")
)

assert df["constant_channel_count"].gt(0).sum() == 21


# 7. 중복 제거 우선순위 설정
df["split_priority"] = df["split"].map({
    "Training": 0,
    "Validation": 1
})

df["parsed_timestamp"] = pd.to_datetime(
    df["timestamp"],
    format="mixed",
    errors="raise"
)

df = df.sort_values([
    "split_priority",
    "parsed_timestamp",
    "path"
]).reset_index(drop=True)


# 8. 적격 파일 중 동일 파형 대표 1개 선택
eligible = df.loc[df["quality_ok"]]

duplicate_indices = eligible.index[
    eligible.duplicated(
        subset=["signal_hash"],
        keep="first"
    )
]

df.loc[
    duplicate_indices,
    "exclusion_reason"
] = "duplicate_waveform"

df["is_representative"] = (
    df["exclusion_reason"].eq("kept")
)


# 9. 학습 및 평가 대상 표시
df["main_train"] = (
    df["is_representative"]
    & ~df["is_separate"]
    & df["split"].eq("Training")
)

df["main_val"] = (
    df["is_representative"]
    & ~df["is_separate"]
    & df["split"].eq("Validation")
)

df["separate_test"] = (
    df["is_representative"]
    & df["is_separate"]
)


# 10. 공통 회차 제외 보완 평가 대상
# 동일 파형 사본 중 하나라도 공통 회차에
# 속하면 보수적으로 보완 평가에서 제외
df["hash_common_session"] = (
    df.groupby("signal_hash")["common_session"]
    .transform("any")
)

df["main_val_no_common"] = (
    df["main_val"]
    & ~df["hash_common_session"]
)


# 11. 데이터 정합성 검사
retained = df.loc[df["is_representative"]]

assert not retained["signal_hash"].duplicated().any()

assert not (
    df["main_train"] & df["main_val"]
).any()

assert not (
    df["main_train"] & df["separate_test"]
).any()

assert not (
    df["main_val"] & df["separate_test"]
).any()

assert (
    df["main_train"].sum()
    + df["main_val"].sum()
    + df["separate_test"].sum()
    == len(retained)
)


# 12. 처리 결과 출력
print("=== Exclusion Summary ===")

print(
    df.groupby([
        "split", "exclusion_reason"
    ]).size().to_string()
)

print("\n=== Hash Conflict Groups ===")
print(len(conflict_hashes))

print("\n=== Final Dataset Counts ===")
print("Main Training:", df["main_train"].sum())
print("Main Validation:", df["main_val"].sum())
print("Validation No Common:", df["main_val_no_common"].sum())
print("Separate Test:", df["separate_test"].sum())
print("Total Retained:", len(retained))
print("Total Excluded:", len(df) - len(retained))


# 13. 신규 Manifest 저장
df = df.drop(columns=[
    "split_priority",
    "parsed_timestamp"
])

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig",
    mode="x"
)

print("\n=== Saved ===")
print(OUTPUT_PATH)
print("Rows:", len(df))
print("Columns:", len(df.columns))