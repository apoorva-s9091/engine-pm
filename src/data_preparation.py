from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import joblib

DATA=Path("CMaps")
OUT=Path("artifacts")
WINDOW=30
RUL_CAP=125
SENSORS=[f"s{i}" for i in range(1,22)]
COLS=["engine","cycle","op1","op2","op3"]+SENSORS

def load(name:str)->pd.DataFrame:
    return pd.read_csv(DATA/name,sep=r"\s+",header=None,names=COLS)

def add_rul(df:pd.DataFrame, final_rul=None)->pd.DataFrame:
    df=df.copy()
    rul=df.groupby("engine")["cycle"].transform("max")-df["cycle"]
    if final_rul is not None:
        rul+=df["engine"].map(final_rul)
    df["rul"]=rul.clip(upper=RUL_CAP)
    return df

def make_windows(df,features,last_only=False):
    X,y=[],[]
    for _, g  in df.groupby("engine"):
        values, rul = g[features].to_numpy(), g["rul"].to_numpy()
        if len(g) < WINDOW:  # pad short histories with the first row
            pad = WINDOW - len(g)
            values = np.vstack([np.repeat(values[:1], pad, axis=0), values])
            rul = np.concatenate([np.repeat(rul[:1], pad), rul])
        ends = [len(values)] if last_only else range(WINDOW, len(values) + 1)
        for end in ends:
            X.append(values[end - WINDOW:end])
            y.append(rul[end - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def main():
    OUT.mkdir(exist_ok=True)

    train = add_rul(load("train_FD001.txt"))
    final = pd.read_csv(DATA / "RUL_FD001.txt", header=None)[0]
    final.index += 1  # engine IDs start at 1
    test = add_rul(load("test_FD001.txt"), final)

    # Split by engine to avoid leakage
    train_ids, val_ids = train_test_split(
        train["engine"].unique(), test_size=0.2, random_state=42)
    tr = train[train["engine"].isin(train_ids)].copy()
    val = train[train["engine"].isin(val_ids)].copy()

    # Drop flat sensors, judged on training engines only
    features = [s for s in SENSORS if tr[s].std() > 0.01]
    print("Kept sensors:", features)

    # EDA: sensor trends for one engine
    tr[tr["engine"] == train_ids[0]].plot(
        x="cycle", y=features, subplots=True, layout=(-1, 3), figsize=(14, 12))
    plt.tight_layout()
    plt.savefig(OUT / "sensor_trends.png")

    scaler = MinMaxScaler().fit(tr[features])
    for df in (tr, val, test):
        df[features] = scaler.transform(df[features])

    X_train, y_train = make_windows(tr, features)
    X_val, y_val = make_windows(val, features)
    X_test, y_test = make_windows(test, features, last_only=True)

    np.savez(OUT / "windows.npz", X_train=X_train, y_train=y_train,
             X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test)
    joblib.dump({"scaler": scaler, "features": features}, OUT / "preprocess.joblib")
    print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)


if __name__ == "__main__":
    main()
