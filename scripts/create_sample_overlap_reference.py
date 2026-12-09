import json
from pathlib import Path

import pandas as pd


OUTPUT_DIR = Path("local_data/full_2p2kw")

sample_path = Path(
    "../Motor_Data_Validation/motor_local_detail.json"
)

# 1. 기존 샘플 상세 검증 결과 읽기
with sample_path.open(
    encoding="utf-8-sig"
) as f:
    sample_data = json.load(f)


# 2. 기존 샘플의 해시 정보 수집
sample_file_hashes = set()
sample_signal_hashes = set()


def collect_hashes(obj):
    if isinstance(obj, dict):
        fp = obj.get("fingerprints_local")

        if isinstance(fp, dict):
            file_hash = fp.get("file_sha256")
            signal_hash = fp.get(
                "exact_ordered_signal"
            )

            if isinstance(file_hash, str) and file_hash:
                sample_file_hashes.add(file_hash)

            if isinstance(signal_hash, str) and signal_hash:
                sample_signal_hashes.add(signal_hash)

        for value in obj.values():
            collect_hashes(value)

    elif isinstance(obj, list):
        for item in obj:
            collect_hashes(item)


collect_hashes(sample_data)

assert sample_file_hashes
assert sample_signal_hashes


# 3. 신규 원본 Manifest 읽기
df = pd.read_csv(
    OUTPUT_DIR / "full_manifest.csv"
)

df["sample_file_match"] = df[
    "file_sha256"
].isin(sample_file_hashes)

df["sample_signal_match"] = df[
    "signal_hash"
].isin(sample_signal_hashes)


# 4. 기존 검증 결과 재현 확인
matched_file_hashes = df.loc[
    df["sample_file_match"],
    "file_sha256"
].nunique()

matched_signal_hashes = df.loc[
    df["sample_signal_match"],
    "signal_hash"
].nunique()

print("=== Sample Overlap ===")
print("Matched file hashes:", matched_file_hashes)
print("Matched signal hashes:", matched_signal_hashes)

assert matched_file_hashes == 1885
assert matched_signal_hashes == 1732

assert not (
    df["split"].eq("Training")
    & df["sample_signal_match"]
).any()


# 5. 기존 샘플 제외 평가 대상 표시
df["main_val_no_sample"] = (
    df["main_val"]
    & ~df["sample_signal_match"]
)

df["main_val_no_common_no_sample"] = (
    df["main_val_no_common"]
    & ~df["sample_signal_match"]
)


# 6. 평가 대상별 라벨 수량 확인
print("\n=== Validation Subsets ===")

for name in [
    "main_val",
    "main_val_no_common",
    "main_val_no_sample",
    "main_val_no_common_no_sample"
]:
    subset = df[df[name]]

    print(f"\n{name}")
    print("Normal:", subset["binary_label"].eq(0).sum())
    print("Fault:", subset["binary_label"].eq(1).sum())
    print("Total:", len(subset))


# 7. 장비별 보완 평가 데이터 확인
print("\n=== No Common Session by Equipment ===")

print(
    df[df["main_val_no_common"]]
    .groupby([
        "equipment", "rpm",
        "rated_current", "label"
    ])
    .size()
    .to_string()
)


# 8. 별도 참조 파일 저장
output = OUTPUT_DIR / "sample_overlap_reference.csv"

df[[
    "split",
    "path",
    "sample_file_match",
    "sample_signal_match",
    "main_val_no_sample",
    "main_val_no_common_no_sample"
]].to_csv(
    output,
    index=False,
    encoding="utf-8-sig",
    mode="x"
)

print("\n=== Saved ===")
print(output)
print("Rows:", len(df))