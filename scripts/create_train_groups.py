from pathlib import Path
import pandas as pd


OUTPUT_DIR = Path("local_data/full_2p2kw")

df = pd.read_csv(
    OUTPUT_DIR / "full_manifest.csv",
    usecols=[
        "split",
        "signal_hash",
        "estimated_session",
        "quality_ok",
        "is_separate",
        "main_train"
    ]
)


# 1. 중복 제거 이전의 적격 Training 데이터
train = df[
    df["split"].eq("Training")
    & df["quality_ok"]
    & ~df["is_separate"]
].copy()


# 2. 회차별 그룹 초기화
sessions = sorted(
    train["estimated_session"].unique()
)

parent = {s: s for s in sessions}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]

    return x


def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[max(root_a, root_b)] = min(
            root_a, root_b
        )


# 3. 동일 파형이 여러 회차에 존재하면 연결
pairs = train[[
    "signal_hash",
    "estimated_session"
]].drop_duplicates()

shared = pairs[
    pairs["signal_hash"].duplicated(keep=False)
]

for _, group in shared.groupby("signal_hash"):
    ids = group["estimated_session"].tolist()

    for session in ids[1:]:
        union(ids[0], session)


# 4. 회차별 학습 분할 그룹 생성
reference = pd.DataFrame({
    "estimated_session": sessions,
    "train_group": [find(s) for s in sessions]
})


# 5. 동일 파형의 그룹 일치 여부 검증
checked = pairs.merge(
    reference,
    on="estimated_session",
    validate="many_to_one"
)

assert checked.groupby(
    "signal_hash"
)["train_group"].nunique().eq(1).all()


# 6. 최종 학습 대상 기준 집계
kept = train[train["main_train"]].merge(
    reference,
    on="estimated_session",
    validate="many_to_one"
)

assert len(kept) == 253492

print("=== Training Group Summary ===")

print("Training files:", len(kept))

print(
    "Original sessions:",
    kept["estimated_session"].nunique()
)

print(
    "Connected groups:",
    kept["train_group"].nunique()
)

print(
    "Hashes spanning multiple sessions:",
    shared["signal_hash"].nunique()
)

print(
    "Largest group files:",
    kept.groupby("train_group").size().max()
)


# 7. 별도 참조 파일 저장
output = OUTPUT_DIR / "train_group_reference.csv"

reference.to_csv(
    output,
    index=False,
    encoding="utf-8-sig",
    mode="x"
)

print("\n=== Saved ===")
print(output)
print("Rows:", len(reference))