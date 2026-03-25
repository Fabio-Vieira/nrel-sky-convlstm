from pathlib import Path
import requests
from datetime import datetime, timedelta
from zipfile import ZipFile
import shutil

# ====================== CONFIGURATION ======================
base_url = "https://midcdmz.nrel.gov/tsi/SRRLASI"
start_date = datetime(2024, 12, 1)
end_date = datetime(2025, 12, 31)

TARGET_SUFFIX = "_12.jpg"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
final_image_dir = PROJECT_ROOT / "data" / "raw" / "images"
temp_dir = PROJECT_ROOT / "data" / "raw" / "temp"
legacy_extract_dir = temp_dir / "temp_extract"

final_image_dir.mkdir(parents=True, exist_ok=True)
temp_dir.mkdir(parents=True, exist_ok=True)

# Clean up old leftover extraction folder from previous script versions
if legacy_extract_dir.exists() and legacy_extract_dir.is_dir():
    shutil.rmtree(legacy_extract_dir)

# ====================== MAIN LOOP ======================
current_date = start_date
total_kept = 0

print("Starting download + selective extraction...\n")

while current_date <= end_date:
    date_str = current_date.strftime("%Y%m%d")
    year_str = current_date.strftime("%Y")
    url = f"{base_url}/{year_str}/{date_str}.zip"
    zip_path = temp_dir / f"{date_str}.zip"

    if any(final_image_dir.glob(f"{date_str}*{TARGET_SUFFIX}")):
        print(f"{date_str} -> already processed, skipping")
        current_date += timedelta(days=1)
        continue

    try:
        print(f"{date_str} -> downloading... ", end="")
        response = requests.get(url, timeout=60)
        if response.status_code != 200:
            print(f"X HTTP {response.status_code}")
            current_date += timedelta(days=1)
            continue

        with open(zip_path, "wb") as f:
            f.write(response.content)
        print("OK ", end="")

        kept = False

        with ZipFile(zip_path, "r") as zip_ref:
            for member in zip_ref.namelist():
                member_name = Path(member).name

                if not member_name.lower().endswith(TARGET_SUFFIX):
                    continue

                dst = final_image_dir / member_name
                final_dst = dst
                counter = 1

                while final_dst.exists():
                    final_dst = final_image_dir / f"{dst.stem}_{counter}{dst.suffix}"
                    counter += 1

                with zip_ref.open(member) as source, open(final_dst, "wb") as target:
                    shutil.copyfileobj(source, target)

                print(f"kept -> {member_name}")
                kept = True
                total_kept += 1

        if zip_path.exists():
            zip_path.unlink()

        if not kept:
            print(f"(no {TARGET_SUFFIX} image today)")

    except Exception as e:
        print(f"X error: {e}")
        if zip_path.exists():
            zip_path.unlink()

    current_date += timedelta(days=1)

# Final cleanup: remove any leftover legacy extraction folder
if legacy_extract_dir.exists() and legacy_extract_dir.is_dir():
    shutil.rmtree(legacy_extract_dir)

# Optional: remove temp_dir too if it is empty
if temp_dir.exists() and not any(temp_dir.iterdir()):
    temp_dir.rmdir()

print("\nALL DONE!")
print(f"-> {total_kept} sky images ({TARGET_SUFFIX}) saved in: {final_image_dir}")
print("-> Temporary files deleted. Only selected images remain!")