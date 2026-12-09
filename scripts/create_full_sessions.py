import os
import sqlite3
from pathlib import Path
from contextlib import closing

import pandas as pd


# 1. 기존 검증 DB 읽기 전용 연결
db_path = Path(os.environ["AUDIT_DB"]).resolve()

with closing(sqlite3.connect(
    db_path.as_uri() + "?mode=ro", uri=True
)) as conn:
    df = pd.read_sql_query("""
        SELECT split, path, equipment, sensor,
               record_date, timestamp, duration
        FROM records
    """, conn)


# 2. 기본 정합성 확인
assert len(df) == 343744
assert not df.isna().any().any()
assert not df.duplicated(["split", "path"]).any()
assert df["duration"].eq(1.0).all()


# 3. 기록 시작 및 종료 시각 계산
df["start"] = pd.to_datetime(
    df["timestamp"], format="mixed", errors="raise"
)

assert df["start"].dt.strftime("%Y-%m-%d").eq(
    df["record_date"]
).all()

df["end"] = df["start"] + pd.Timedelta(seconds=1)


# 4. 동일 장비, 센서, 날짜 기준 정렬
keys = ["equipment", "sensor", "record_date"]

df = df.sort_values(
    keys + ["start", "split", "path"]
).reset_index(drop=True)


# 5. 이전 기록들의 최대 종료 시각 계산
df["max_end"] = df.groupby(
    keys, sort=False
)["end"].cummax()

previous_end = df.groupby(
    keys, sort=False
)["max_end"].shift(1)


# 6. 300초 초과 시 새로운 회차 생성
new_session = (
    previous_end.isna()
    | (
        (df["start"] - previous_end)
        > pd.Timedelta(seconds=300)
    )
)

df["estimated_session"] = new_session.cumsum()


# 7. Training과 Validation 공통 회차 확인
df["common_session"] = (
    df.groupby("estimated_session")["split"]
    .transform("nunique")
    .gt(1)
)


# 8. 결과 집계
total_sessions = df["estimated_session"].nunique()

common_sessions = df.loc[
    df["common_session"], "estimated_session"
].nunique()

print("=== Total Sessions ===")
print(total_sessions)

print("\n=== Common Sessions ===")
print(common_sessions)

print("\n=== Sessions by Split ===")
print(df.groupby("split")["estimated_session"].nunique())

print("\n=== Common Session Files by Split ===")
print(df[df["common_session"]].groupby("split").size())


# 9. 기존 검사 결과와 대조
assert total_sessions == 12509
assert common_sessions == 148

assert df[df["common_session"]].groupby(
    "split"
).size().to_dict() == {
    "Training": 13555,
    "Validation": 6994
}


# 10. 신규 회차 참조 파일 저장
output = Path(
    "local_data/full_2p2kw/session_reference.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)

if output.exists():
    raise FileExistsError(output)

df[[
    "split",
    "path",
    "estimated_session",
    "common_session"
]].to_csv(output, index=False, encoding="utf-8-sig")

print("\n=== Saved ===")
print(output)
print("Rows:", len(df))