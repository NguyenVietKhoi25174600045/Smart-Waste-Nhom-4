from pathlib import Path
import shutil
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()

selected = filedialog.askdirectory(
    title="Chon thu muc RealWaste chua 9 thu muc anh"
)

root.destroy()

if not selected:
    print("Ban chua chon thu muc!")
    raise SystemExit

source = Path(selected)
destination = Path(__file__).resolve().parent / "dataset_images"

groups = {
    "Nhom_1_Tai_che": [
        "Cardboard", "Glass", "Metal", "Paper", "Plastic"
    ],
    "Nhom_2_Thuc_pham": [
        "Food Organics"
    ],
    "Nhom_3_Rac_khac": [
        "Miscellaneous Trash", "Textile Trash", "Vegetation"
    ]
}

missing = [
    folder
    for folders in groups.values()
    for folder in folders
    if not (source / folder).is_dir()
]

if missing:
    print("Thieu thu muc:", missing)
    print("Vui long chon dung thu muc RealWaste!")
    raise SystemExit

total = 0

print("=" * 50)
print("BAT DAU SAP XEP DU LIEU")
print("=" * 50)

for group, folders in groups.items():
    target = destination / group
    target.mkdir(parents=True, exist_ok=True)

    count = 0

    for folder in folders:
        folder_path = source / folder

        for image in folder_path.iterdir():
            if image.is_file() and image.suffix.lower() in [
                ".jpg", ".jpeg", ".png"
            ]:
                new_name = f"{folder.replace(' ', '_')}_{image.name}"

                shutil.copy2(image, target / new_name)
                count += 1

    total += count
    print(f"{group}: {count} anh")

print("=" * 50)
print(f"Tong so anh: {total}")
print("HOAN THANH SAP XEP DU LIEU!")
print(f"Thu muc ket qua: {destination}")
print("=" * 50)