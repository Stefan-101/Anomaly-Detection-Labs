import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from pyod.utils.utility import standardizer
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA

data = sio.loadmat("../shuttle.mat")
X = data["X"].astype(float)
y = data["y"].ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6, random_state=0, stratify=y)
X_train, X_test = standardizer(X_train, X_test)
cont = np.mean(y_train == 1)

pca = PCA(contamination=cont)
pca.fit(X_train)

var = pca.explained_variance_
ratio = var / var.sum()
plt.bar(range(1, len(var) + 1), ratio, label="individual")
plt.step(range(1, len(var) + 1), np.cumsum(ratio), where="mid", c="k", label="cumulative")
plt.legend(); plt.title("shuttle - explained variance")

ba_train = balanced_accuracy_score(y_train, pca.labels_)
y_pred_test = pca.predict(X_test)
ba_test = balanced_accuracy_score(y_test, y_pred_test)
print(f"PCA BA train={ba_train} test={ba_test}")

kpca = KPCA(contamination=cont, sampling=True, subset_size=2000, random_state=0)
kpca.fit(X_train)
ba_train = balanced_accuracy_score(y_train, kpca.predict(X_train))
ba_test = balanced_accuracy_score(y_test, kpca.predict(X_test))
print(f"KPCA BA train={ba_train} test={ba_test}")

plt.show()
