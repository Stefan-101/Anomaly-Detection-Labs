import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
CONT = 0.1


def plot3d(X, labels, title):
    ax = plt.figure().add_subplot(projection="3d")
    ax.scatter(*X[labels == 0].T, c="tab:blue", s=6)
    ax.scatter(*X[labels == 1].T, c="tab:red", s=12)
    ax.set_title(title)


mean = [5, 10, 2]
cov = [[3, 2, 2], [2, 10, 1], [2, 1, 2]]
X = rng.multivariate_normal(mean=mean, cov=cov, size=500)
plot3d(X, np.zeros(len(X), dtype=int), "raw data")

Xc = X - X.mean(axis=0)
Sigma = Xc.T @ Xc / 500
eigvals, P = np.linalg.eigh(Sigma)

order = np.argsort(eigvals)[::-1]
eigvals, P = eigvals[order], P[:, order]
print("eigenvalues (variance along each PC):", eigvals)

ratio = eigvals / eigvals.sum()
cumulative = np.cumsum(ratio)
plt.figure()
plt.bar(range(1, 4), ratio, label="individual")
plt.step(range(1, 4), cumulative, where="mid", c="k", label="cumulative")
plt.xlabel("principal component"); plt.ylabel("explained variance ratio"); plt.legend()

Z = Xc @ P

for pc in (2, 1):
    score = np.abs(Z[:, pc] - Z[:, pc].mean())
    threshold = np.quantile(score, 1 - CONT)
    labels = (score > threshold).astype(int)
    plot3d(X, labels, f"outliers along PC{pc + 1}")

Zn = Z / np.sqrt(eigvals)
score = np.sum(Zn ** 2, axis=1)
threshold = np.quantile(score, 1 - CONT)
labels = (score > threshold).astype(int)
plot3d(X, labels, "outliers - normalized distance on all PCs")

plt.show()
