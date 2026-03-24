#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 24 09:06:45 2025

@author: ekoinstruments
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import requests
from datetime import datetime, timedelta
from zipfile import ZipFile
import shutil

# ====================== CONFIGURATION ======================
base_url = "https://midcdmz.nrel.gov/tsi/SRRLASI"
start_date = datetime(2024, 12, 1)
end_date = datetime(2025, 12, 1)   # change as needed

# Where to store ONLY the good _11 images
final_image_dir = os.path.expanduser("~/asi-image-model/data/images")    
os.makedirs(final_image_dir, exist_ok=True)

# Temporary folder for downloading + extracting
temp_dir = os.path.expanduser("~/asi-image-model/data/NREL-temp-zips")
os.makedirs(temp_dir, exist_ok=True)

# ====================== MAIN LOOP ======================
current_date = start_date
total_kept = 0

print("Starting download + selective extraction...\n")

while current_date <= end_date:
    date_str = current_date.strftime("%Y%m%d")
    year_str = current_date.strftime("%Y")
    url = f"{base_url}/{year_str}/{date_str}.zip"
    zip_path = os.path.join(temp_dir, f"{date_str}.zip")

    # Download
    try:
        print(f"{date_str} → downloading... ", end="")
        response = requests.get(url, timeout=30)
        if response.status_code != 200:
            print(f"✗ HTTP {response.status_code}")
            current_date += timedelta(days=1)
            continue

        with open(zip_path, 'wb') as f:
            f.write(response.content)
        print("✓ ", end="")

        # Extract and keep only the _11 image
        with ZipFile(zip_path, 'r') as zip_ref:
            # Temporary extraction folder (we delete it right after)
            extract_path = os.path.join(temp_dir, "temp_extract")
            zip_ref.extractall(extract_path)

            kept = False
            for root, _, files in os.walk(extract_path):
                for file in files:
                    if file.endswith("_12.jpg"):
                        src = os.path.join(root, file)
                        dst = os.path.join(final_image_dir, file)

                        # Avoid overwriting (very rare, but safe)
                        base, ext = os.path.splitext(dst)
                        counter = 1
                        final_dst = dst
                        while os.path.exists(final_dst):
                            final_dst = f"{base}_{counter}{ext}"
                            counter += 1

                        shutil.move(src, final_dst)
                        print(f"kept → {file}")
                        kept = True
                        total_kept += 1

            # Clean up everything else
            shutil.rmtree(extract_path)   # delete extracted folder
            os.remove(zip_path)           # delete the zip

            if not kept:
                print("(no _12 image today)")

    except Exception as e:
        print(f"✗ error: {e}")

    # Next day
    current_date += timedelta(days=1)

print("\nALL DONE!")
print(f"→ {total_kept} sky images (_11.jpg) saved in: {final_image_dir}")
print("→ Temporary files deleted. Only clean images remain!")
