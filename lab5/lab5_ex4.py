import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers

keras.utils.set_random_seed(0)

(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
x_train = (x_train / 255.0).astype("float32")[..., None]
x_test = (x_test / 255.0).astype("float32")[..., None]


def add_noise(a):
    noise = tf.random.normal(a.shape) * 0.35
    return tf.clip_by_value(a + noise, 0.0, 1.0).numpy()


x_train_noisy = add_noise(x_train)
x_test_noisy = add_noise(x_test)


class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
            layers.Conv2D(4, 3, strides=2, padding="same", activation="relu"),
        ])
        self.decoder = keras.Sequential([
            layers.Conv2DTranspose(4, 3, strides=2, padding="same", activation="relu"),
            layers.Conv2DTranspose(8, 3, strides=2, padding="same", activation="relu"),
            layers.Conv2D(1, 3, padding="same", activation="relu")
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


def recon_error(model, A):
    A_hat = model.predict(A, verbose=0)
    return np.mean((A - A_hat) ** 2, axis=(1, 2, 3))


def train_and_report(train_input, title):
    model = ConvAutoencoder()
    model.compile(optimizer="adam", loss="mse")
    model.fit(train_input, x_train, epochs=10, batch_size=64,
              validation_data=(x_test, x_test), verbose=0)
    err_train = recon_error(model, x_train)
    threshold = err_train.mean() + err_train.std()
    acc_clean = np.mean(recon_error(model, x_test) <= threshold)
    acc_noisy = np.mean(recon_error(model, x_test_noisy) > threshold)
    print(f"{title}: acc on clean={acc_clean}, acc on noisy={acc_noisy}")

    rows = [
        (x_test, "original"),
        (x_test_noisy, "noisy"),
        (model.predict(x_test[:5], verbose=0), "recon of original"),
        (model.predict(x_test_noisy[:5], verbose=0), "recon of noisy"),
    ]
    fig, axes = plt.subplots(4, 5, figsize=(8, 7))
    for r, (imgs, name) in enumerate(rows):
        for c in range(5):
            axes[r, c].imshow(imgs[c].squeeze(), cmap="gray")
            axes[r, c].axis("off")
        axes[r, 0].set_title(name, loc="left", fontsize=9)
    fig.suptitle(title)


train_and_report(x_train, "plain autoencoder")
train_and_report(x_train_noisy, "denoising autoencoder")

plt.show()
