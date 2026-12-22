import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.utils.utility import standardizer
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA

# Ex 1
np.random.seed(1)
X, _ = make_blobs(n_samples=500, centers=[(0, 0)], random_state=1)
vectors = np.random.multivariate_normal([0, 0], np.eye(2), size=5)
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)    # unit length
X_test = np.random.uniform(-3, 3, size=(500, 2))

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, bins in zip(axs, [5, 15, 40]):
    scores = np.zeros(500)
    for v in vectors:
        hist, edges = np.histogram(X @ v, bins=bins, range=(-5, 5))
        prob = hist / hist.sum()
        idx = np.clip(np.digitize(X_test @ v, edges) - 1, 0, bins - 1)
        scores += prob[idx]
    scores = scores / 5                       # low = anomaly
    sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=scores, s=10)
    fig.colorbar(sc, ax=ax)
    ax.set_title('%d bins' % bins)
plt.show()

# Ex 2
for centers in [[(10, 0), (0, 10)], [(0, 10, 0), (10, 0, 10)]]:
    dim = len(centers[0])
    X, _ = make_blobs(n_samples=[500, 500], centers=centers, cluster_std=1, random_state=1)
    X_test = np.random.uniform(-10, 20, size=(1000, dim))

    for neurons, bins in [([500, 100], 10), ([64, 32], 30)]:
        models = [IForest(contamination=0.02),
                  DIF(contamination=0.02, hidden_neurons=neurons),
                  LODA(contamination=0.02, n_bins=bins)]
        names = ['IForest', 'DIF %s' % neurons, 'LODA %d bins' % bins]
        fig = plt.figure(figsize=(16, 5))
        for i in range(3):
            models[i].fit(X)
            scores = models[i].decision_function(X_test)
            if dim == 2:
                ax = fig.add_subplot(1, 3, i + 1)
            else:
                ax = fig.add_subplot(1, 3, i + 1, projection='3d')
            ax.scatter(*X_test.T, c=scores, s=10)
            ax.set_title(names[i])
        plt.show()
# IForest: horizontal/vertical bands because it splits parallel to the axes
# DIF: smoother map, the splits are made in a non-linear random space
# LODA: oblique bands, each histogram gives the same score along a line w*x = const

# Ex 3
data = loadmat('shuttle.mat')
X, y = data['X'], data['y'].ravel()
ba = {'IForest': [], 'DIF': [], 'LODA': []}
auc = {'IForest': [], 'DIF': [], 'LODA': []}
for i in range(10):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=i)
    X_train, X_test = standardizer(X_train, X_test)
    c = y_train.mean()
    models = {'IForest': IForest(contamination=c), 'DIF': DIF(contamination=c), 'LODA': LODA(contamination=c)}
    for name in models:
        models[name].fit(X_train)
        ba[name].append(balanced_accuracy_score(y_test, models[name].predict(X_test)))
        auc[name].append(roc_auc_score(y_test, models[name].decision_function(X_test)))

for name in ba:
    print(name, 'mean BA =', np.mean(ba[name]), 'mean AUC =', np.mean(auc[name]))
