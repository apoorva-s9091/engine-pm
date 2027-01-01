"""Final comparison of baseline and LSTM on the untouched test set."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from train_baseline import summarize

OUT = Path("artifacts")
RUL_CAP = 125


def main():
    data = np.load(OUT / "windows.npz")
    X_test, y_test = data["X_test"], data["y_test"]

    rf = joblib.load(OUT / "baseline_rf.joblib")
    lstm = tf.keras.models.load_model(OUT / "lstm.keras")

    preds = {
        "Random Forest": rf.predict(summarize(X_test)),
        "LSTM": lstm.predict(X_test, verbose=0).ravel() * RUL_CAP,
    }
    for name, pred in preds.items():
        rmse = np.sqrt(np.mean((pred - y_test) ** 2))
        mae = np.mean(np.abs(pred - y_test))
        print(f"{name:14s} test RMSE {rmse:.2f} | MAE {mae:.2f}")

    order = np.argsort(y_test)
    plt.figure(figsize=(10, 5))
    plt.plot(y_test[order], color="black", label="Actual")
    for name, pred in preds.items():
        plt.plot(pred[order], ".", label=name)
    plt.xlabel("Test engines (sorted by actual RUL)")
    plt.ylabel("Remaining cycles")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "test_predictions.png", dpi=150)


if __name__ == "__main__":
    main()