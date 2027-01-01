"""Step 4: LSTM for remaining useful life (TensorFlow/Keras).

Normal run:     python src/train_lstm_tf.py
With live view: python src/train_lstm_tf.py --viz
"""
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras import layers

OUT = Path("artifacts")
RUL_CAP = 125  # targets are scaled to 0-1 by this


def build_model(window: int, n_features: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        layers.Input(shape=(window, n_features)),
        layers.LSTM(64, return_sequences=True, name="lstm_1"),
        layers.Dropout(0.2),
        layers.LSTM(32, name="lstm_2"),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu", name="dense_1"),
        layers.Dense(1, activation="linear", name="output"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss="mse",
    )
    return model


def main():
    visualize = "--viz" in sys.argv
    tf.keras.utils.set_random_seed(42)
    data = np.load(OUT / "windows.npz")
    X_train, y_train = data["X_train"], data["y_train"] / RUL_CAP
    X_val, y_val = data["X_val"], data["y_val"] / RUL_CAP

    model = build_model(X_train.shape[1], X_train.shape[2])
    model.summary()

    callbacks = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True)]
    if visualize:
        from live_viz import LiveNeurons

        i = int(np.argmin(np.abs(data["y_val"] - 30)))  # near-failure sample
        callbacks.append(LiveNeurons(X_val[i], true_rul=data["y_val"][i]))

    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=60, batch_size=128, callbacks=callbacks, verbose=2)

    pred = model.predict(X_val, verbose=0).ravel() * RUL_CAP
    val_rmse = np.sqrt(np.mean((pred - data["y_val"]) ** 2))
    print(f"Best val RMSE: {val_rmse:.2f}")

    # A visualization run must not overwrite the main model
    name = "lstm_viz.keras" if visualize else "lstm.keras"
    model.save(OUT / name)


if __name__ == "__main__":
    main()