import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score

keras.utils.set_random_seed(0)

data = sio.loadmat("../shuttle.mat")
X = data["X"].astype("float32")
y = data["y"].ravel()
cont = y.mean()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
lo, hi = np.min(X_train, axis=0), np.max(X_train, axis=0)
X_train = (X_train - lo) / (hi - lo)
X_test = (X_test - lo) / (hi - lo)


class Autoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            layers.Dense(8, activation="relu"),
            layers.Dense(5, activation="relu"),
            layers.Dense(3, activation="relu")
        ])
        self.decoder = keras.Sequential([
            layers.Dense(5, activation="relu"),
            layers.Dense(8, activation="relu"),
            layers.Dense(9, activation="sigmoid")
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder()
model.compile(optimizer="adam", loss="mse")
history = model.fit(
    X_train, X_train,
    epochs=100, batch_size=1024,
    validation_data=(X_test, X_test),
    verbose=0,
)
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="validation")
plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.yscale("log")


def recon_error(A):
    A_hat = model.predict(A, verbose=0)
    return np.mean((A - A_hat) ** 2, axis=1)


err_train = recon_error(X_train)
err_test = recon_error(X_test)
threshold = np.quantile(err_train, 1 - cont)
print("BA train:", balanced_accuracy_score(y_train, err_train > threshold))
print("BA test:", balanced_accuracy_score(y_test, err_test > threshold))

plt.show()
