from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

OUT=Path("artifacts")

def summarize(X:np.ndarray)->np.ndarray:
    return np.hstack([
        X[:,-1],
        X.mean(axis=1),
        X.std(axis=1),
        X.min(axis=1),
        X.max(axis=1),  
        X[:,-1]-X[:,0]
        ])

def rmse(model,X,y)->float:
    return float(np.sqrt(mean_squared_error(y, model.predict(summarize(X)))))

def main():
    data=np.load(OUT/"windows.npz")
    model=RandomForestRegressor(
        n_estimators=200, min_samples_leaf=20, max_features=0.33, n_jobs=-1, random_state=42)
    model.fit(summarize(data["X_train"]), data["y_train"])
    train_rmse=rmse(model,data["X_train"],data["y_train"])
    val_rmse=rmse(model,data["X_val"],data["y_val"])
    print(f"Train rmse: {train_rmse:.2f}, Val rmse: {val_rmse:.2f}")
    print(f"Val rmse / Train rmse: {val_rmse/train_rmse:.1f}x")
    joblib.dump(model, OUT/"baseline_rf.joblib")

if __name__=="__main__":
    main()