"""Keras callback: live view of neuron activations, prediction and loss."""
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.collections import LineCollection

RUL_CAP = 125
CMAP = plt.get_cmap("coolwarm")


def positions(n, x, per_col=16):
    """Lay n neurons out in columns of at most per_col, centred on x."""
    cols = int(np.ceil(n / per_col))
    rows = min(n, per_col)
    pts = []
    for i in range(n):
        c, r = divmod(i, per_col)
        y = 0.5 if rows == 1 else 1 - r / (rows - 1)
        pts.append((x + (c - (cols - 1) / 2) * 0.17, y))
    return np.array(pts)


class LiveNeurons(tf.keras.callbacks.Callback):
    def __init__(self, sample, true_rul=None):
        super().__init__()
        self.sample = sample[None]
        self.true_rul = true_rul
        self.train_loss, self.val_loss = [], []

    def on_train_begin(self, logs=None):
        plt.ion()
        self.fig, (self.ax, self.loss_ax) = plt.subplots(
            2, 1, figsize=(12, 8), height_ratios=[3, 1], layout="constrained")
        self.fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1, 1), CMAP),
                          ax=self.ax, label="activation (scaled per layer)")

    def forward(self, cycles):
        """Run the first `cycles` time steps, keeping each layer's output."""
        x = tf.constant(self.sample[:, :cycles])
        steps = [(None, np.array(x[0, -1]))]
        for layer in self.model.layers:
            x = layer(x, training=False)
            if not isinstance(layer, tf.keras.layers.Dropout):
                a = x.numpy()[0]
                steps.append((layer, a[-1] if a.ndim == 2 else a))
        return steps

    def draw_network(self, epoch):
        """Draw all neurons and connections, then send dots through them."""
        ax = self.ax
        ax.clear()
        ax.set_facecolor("#111827")
        layers, gaps = [], []
        for col, (layer, a) in enumerate(self.forward(self.sample.shape[1])):
            pos = positions(len(a), col * 1.3)
            if layer is not None:
                w = layer.get_weights()[0]
                if isinstance(layer, tf.keras.layers.LSTM):
                    n = layer.units  # candidate-memory block of the input weights
                    w = w[:, 2 * n:3 * n]
                prev_pos, prev_a, _ = layers[-1]
                flow = prev_a[:, None] * w  # signal on each connection
                flow = flow / (np.abs(flow).max() + 1e-9)
                src, dst = np.indices(flow.shape).reshape(2, -1)
                v = flow.ravel()
                colors = CMAP((v + 1) / 2)
                colors[:, 3] = 0.05 + 0.6 * np.abs(v)  # weak lines fade out
                segments = np.stack([prev_pos[src], pos[dst]], axis=1)
                ax.add_collection(LineCollection(
                    segments, colors=colors, linewidths=0.6, zorder=1))
                gaps.append(segments[np.argsort(np.abs(v))[-20:]])
            nodes = ax.scatter(*pos.T, c=np.full((len(a), 1), 0), cmap=CMAP,
                               vmin=-1, vmax=1, s=90, edgecolors="white",
                               linewidths=0.6, zorder=2)
            name = "input" if layer is None else layer.name
            ax.text(col * 1.3, 1.07, f"{name}\n{len(a)}", ha="center",
                    color="white")
            layers.append((pos, a, nodes))

        ax.set_xlim(-0.6, 5.8)
        ax.set_ylim(-0.08, 1.18)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Epoch {epoch + 1}", pad=12)

        def light(i):
            _, a, nodes = layers[i]
            nodes.set_array(a / max(1.0, np.abs(a).max()))

        dots = ax.scatter([], [], s=25, c="white", zorder=3)
        light(0)
        for i, segments in enumerate(gaps):
            start, end = segments[:, 0], segments[:, 1]
            for step in np.linspace(0, 1, 12):
                dots.set_offsets(start + step * (end - start))
                plt.pause(0.02)
            light(i + 1)
        dots.set_offsets(np.empty((0, 2)))

        result = f"Predicted RUL: {layers[-1][1][0] * RUL_CAP:.0f}"
        if self.true_rul is not None:
            result += f" | Actual: {self.true_rul:.0f}"
        ax.set_title(f"Epoch {epoch + 1} | {result}", pad=12)
        plt.pause(0.5)

    def on_epoch_end(self, epoch, logs=None):
        if not plt.fignum_exists(self.fig.number):
            return  # window closed: keep training without drawing
        self.train_loss.append(logs["loss"])
        self.val_loss.append(logs["val_loss"])
        self.loss_ax.clear()
        x = range(1, len(self.train_loss) + 1)
        self.loss_ax.plot(x, self.train_loss, label="train", marker=".")
        self.loss_ax.plot(x, self.val_loss, label="validation", marker=".")
        self.loss_ax.set(xlabel="epoch", ylabel="MSE", yscale="log")
        self.loss_ax.legend()
        self.draw_network(epoch)

    def on_train_end(self, logs=None):
        plt.ioff()
        plt.show()