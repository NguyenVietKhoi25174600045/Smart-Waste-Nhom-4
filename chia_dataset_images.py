from pathlib import Path
import hashlib
import shutil
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "dataset_images"
OUTPUT = BASE / "dataset_split"
RESULT = BASE / "ket_qua_hinh_anh"

RESULT.mkdir(exist_ok=True)

groups = [
    "Nhom_1_Tai_che",
    "Nhom_2_Thuc_pham",
    "Nhom_3_Rac_khac"
]

records = []
hashes = {}
duplicates = []
conflicts = set()

for group in groups:
    for file in sorted((SOURCE / group).rglob("*")):
        if not file.is_file():
            continue

        if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        try:
            with Image.open(file) as img:
                img.load()
        except Exception:
            continue

        file_hash = hashlib.sha256(file.read_bytes()).hexdigest()

        if file_hash in hashes:
            original = hashes[file_hash]

            duplicates.append({
                "Anh_goc": original["path"],
                "Anh_trung": str(file),
                "Nhom": group
            })

            if original["label"] != group:
                conflicts.add(file_hash)

            continue

        record = {
            "path": str(file),
            "label": group,
            "hash": file_hash
        }

        hashes[file_hash] = record
        records.append(record)

df = pd.DataFrame(records)

df = df[~df["hash"].isin(conflicts)].reset_index(drop=True)

train, temp = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

val, test = train_test_split(
    temp,
    test_size=0.50,
    stratify=temp["label"],
    random_state=42
)

datasets = {
    "train": train,
    "val": val,
    "test": test
}

if OUTPUT.exists():
    raise SystemExit(
        "dataset_split da ton tai. "
        "Hay doi ten thu muc cu truoc khi chay lai."
    )

summary = []
manifest = []

for split, data in datasets.items():
    for group in groups:
        folder = OUTPUT / split / group
        folder.mkdir(parents=True, exist_ok=True)

        group_data = data[data["label"] == group]

        for _, row in group_data.iterrows():
            source_file = Path(row["path"])

            new_name = row["hash"][:16] + "_" + source_file.name

            target_file = folder / new_name

            shutil.copy2(source_file, target_file)

            manifest.append({
                "Split": split,
                "Nhom": group,
                "Anh_goc": str(source_file),
                "Anh_dich": str(target_file)
            })

        summary.append({
            "Tap_du_lieu": split,
            "Nhom": group,
            "So_luong_anh": len(group_data)
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULT / "thong_ke_chia_du_lieu.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(manifest).to_csv(
    RESULT / "danh_sach_chia_du_lieu.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    duplicates,
    columns=["Anh_goc", "Anh_trung", "Nhom"]
).to_csv(
    RESULT / "danh_sach_anh_trung.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 60)
print("KET QUA CHIA DU LIEU")
print("=" * 60)
print("So anh trung phat hien:", len(duplicates))
print("So hash xung dot nhan:", len(conflicts))
print("So anh sau khi loc:", len(df))

print(summary_df.to_string(index=False))

print("=" * 60)
print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))
print("Tong:", len(df))
print("HOAN THANH!")