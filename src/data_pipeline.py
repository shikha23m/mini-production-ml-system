import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

DATA_PATH = "data/creditcard.csv"
TARGET = "Class"
V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", "Amount"] + V_COLS


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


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
    """Table with size, fraud count, fraud rate and time range per split."""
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
    assert (summary["frauds"] > 0).all(), "A split has zero frauds. Adjust the cutoffs."
    return summary


def hour_of_day(x):
    """Convert seconds-since-start into hour of day (0-24)."""
    return (x % 86400) / 3600


def log1p_amount(x):
    """log(1 + Amount); clip at 0 so negative or odd values can't produce NaN."""
    return np.log1p(np.clip(x, 0, None))


def build_preprocessor():
    amount = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(log1p_amount)),
        ("scaler", RobustScaler()),
    ])
    hour = Pipeline([
        ("hour", FunctionTransformer(hour_of_day)),
        ("imputer", SimpleImputer(strategy="median")),
    ])
    v_features = SimpleImputer(strategy="median")

    return ColumnTransformer([
        ("amount", amount, ["Amount"]),
        ("hour", hour, ["Time"]),
        ("v", v_features, V_COLS),
    ])


if __name__ == "__main__":
    df = load_data()
    print(f"Total rows: {len(df)}, total frauds: {int(df[TARGET].sum())}, "
          f"overall fraud rate: {df[TARGET].mean()*100:.4f}%\n")

    train, val, test = temporal_split(df)
    summary = summarize_splits(train, val, test)
    print(summary.to_string(index=False))

    assert train["Time"].max() <= val["Time"].min(), "train/val overlap in time"
    assert val["Time"].max() <= test["Time"].min(), "val/test overlap in time"
    print("\nTemporal ordering check passed: train < validation < test")

    summary.to_csv("reports/split_summary.csv", index=False)
    print("Saved to reports/split_summary.csv")

    # Leak-free usage demo: FIT on train only, TRANSFORM val/test
    preproc = build_preprocessor()
    X_train = preproc.fit_transform(train[RAW_FEATURES])
    X_val = preproc.transform(val[RAW_FEATURES])
    X_test = preproc.transform(test[RAW_FEATURES])
    print("Shapes:", X_train.shape, X_val.shape, X_test.shape)