import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW = Path("data/raw/emails.csv")
OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(RAW)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)

    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    print(f"[OK] Wrote {len(train_df)} train and {len(val_df)} val rows.")

if __name__ == "__main__":
    main()
