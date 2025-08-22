import pandas as pd
from pathlib import Path

csv_dir = Path("/home/stackops/Document_OCR_T3/data/output_2/distilled_data")
for csv_file in csv_dir.glob("*.csv"):
    df = pd.read_csv(csv_file)
    if df["transcription"].isna().any():
        print(f"Found NaN in {csv_file}")
        df["transcription"] = df["transcription"].fillna("").astype(str)
        df.to_csv(csv_file, index=False, encoding="utf-8")
