import os
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

all_texts = []

for file in os.listdir(RAW_DIR):
    if file.endswith(".txt"):
        with open(RAW_DIR / file, "r", encoding="utf-8") as f:
            all_texts.append(f.read())

# ---------------------------------------------
# Handle small datasets safely
# ---------------------------------------------
if len(all_texts) < 2:
    print("WARNING: Not enough samples to split. Saving everything as train.jsonl")

    with open(PROCESSED_DIR / "train.jsonl", "w", encoding="utf-8") as f:
        for t in all_texts:
            f.write(json.dumps({"text": t}) + "\n")

    # create empty test file
    open(PROCESSED_DIR / "test.jsonl", "w").close()

    print("Done (no split needed).")
    exit()

# ---------------------------------------------
# Normal train-test split
# ---------------------------------------------
train, test = train_test_split(all_texts, test_size=0.1, random_state=42)

with open(PROCESSED_DIR / "train.jsonl", "w", encoding="utf-8") as f:
    for t in train:
        f.write(json.dumps({"text": t}) + "\n")

with open(PROCESSED_DIR / "test.jsonl", "w", encoding="utf-8") as f:
    for t in test:
        f.write(json.dumps({"text": t}) + "\n")

print("Data preparation complete!")
