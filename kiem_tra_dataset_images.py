from pathlib import Path
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset_images"
OUTPUT = BASE / "ket_qua_hinh_anh"

OUTPUT.mkdir(exist_ok=True)

groups = [
    "Nhom_1_Tai_che",
    "Nhom_2_Thuc_pham",
    "Nhom_3_Rac_khac"
]

results = []
errors = []

for group in groups:
    folder = DATASET / group
    valid = 0
    invalid = 0

    for file in folder.rglob("*"):
        if file.is_file() and file.suffix.lower() in [
            ".jpg", ".jpeg", ".png"
        ]:
            try:
                with Image.open(file) as img:
                    img.verify()
                with Image.open(file) as img:
                    img.load()
                valid += 1

            except Exception:
                invalid += 1
                errors.append(str(file))

    results.append({
        "Nhom_rac": group,
        "Anh_hop_le": valid,
        "Anh_loi": invalid,
        "Tong_so_anh": valid + invalid
    })

df = pd.DataFrame(results)

print("=" * 65)
print("KET QUA KIEM TRA DU LIEU HINH ANH")
print("=" * 65)
print(df.to_string(index=False))
print("=" * 65)
print("Tong so anh:", df["Tong_so_anh"].sum())
print("Anh hop le:", df["Anh_hop_le"].sum())
print("Anh loi:", df["Anh_loi"].sum())

df.to_csv(
    OUTPUT / "thong_ke_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

(OUTPUT / "danh_sach_anh_loi.txt").write_text(
    "\n".join(errors),
    encoding="utf-8"
)

plt.figure(figsize=(10, 6))

bars = plt.bar(
    ["Tai che", "Thuc pham", "Rac khac"],
    df["Anh_hop_le"],
    color=["#16A34A", "#EAB308", "#64748B"]
)

plt.bar_label(bars, padding=4)
plt.title("Phan bo hinh anh theo 3 nhom rac thai")
plt.xlabel("Nhom rac thai")
plt.ylabel("So luong hinh anh")
plt.tight_layout()

plt.savefig(
    OUTPUT / "phan_bo_dataset.png",
    dpi=300
)

plt.show()