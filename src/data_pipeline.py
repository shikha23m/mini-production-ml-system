import pandas as pd

DATA_PATH = "data/creditcard.csv"
TARGET = "Class"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def temporal_split(df, train_frac=0.70, val_frac=0.15):
    """Sort by Time, then cut into train / validation / test (oldest to newest)."""
    df = df.sort_values("Time").reset_index(drop=True)
    df["txn_id"] = df.index.astype(str)          # record ID for serving/batch
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    train = df.iloc[:i_train].copy()
    val = df.iloc[i_train:i_val].copy()
    test = df.iloc[i_val:].copy()
    return train, val, test


def summarize_splits(train, val, test):
    """Return a table with size, fraud count, fraud rate and time range per split."""
    rows = []
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        rows.append({
            "split": name,
            "rows": len(part),
            "frauds": int(part[TARGET].sum()),
            "fraud_rate_%": round(part[TARGET].mean() * 100, 4),
            "time_start_s": part["Time"].min(),
            "time_end_s": part["Time"].max(),
        })
    summary = pd.DataFrame(rows)

    # Safety check: every split must contain frauds
    assert (summary["frauds"] > 0).all(), "A split has zero frauds. Adjust the cutoffs."
    return summary


if __name__ == "__main__":
    df = load_data()
    print(f"Total rows: {len(df)}, total frauds: {int(df[TARGET].sum())}, "
          f"overall fraud rate: {df[TARGET].mean()*100:.4f}%\n")

    train, val, test = temporal_split(df)
    summary = summarize_splits(train, val, test)
    print(summary.to_string(index=False))

    assert train["Time"].max() <= val["Time"].min(), "train/val overlap in time"
    assert val["Time"].max() <= test["Time"].min(), "val/test overlap in time"
    print("Temporal ordering check passed: train < validation < test")

    # Save for the report
    summary.to_csv("reports/split_summary.csv", index=False)
    print("\nSaved to reports/split_summary.csv")