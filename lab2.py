import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from pyod.utils.data import generate_data_clusters
from pyod.utils.utility import standardizer
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.combination import average, maximization


def leverage(X):
    X = np.column_stack([X, np.ones(len(X))])
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    return np.diag(H)


# Ex 1
np.random.seed(1)
types = np.repeat([0, 1, 2, 3], 50)     # regular, high var x, high var y, high var x and y
x_std = np.array([1, 5, 1, 5])[types]
y_std = np.array([1, 1, 5, 5])[types]

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, (mu, var) in zip(axs, [(0, 1), (0, 4), (3, 1)]):
    x = np.random.normal(0, x_std)
    y = 2 * x + 1 + np.random.normal(mu, y_std * np.sqrt(var))
    top = np.argsort(leverage(x))[-10:]
    ax.scatter(x, y, c=types, s=10)
    ax.scatter(x[top], y[top], s=80, facecolors='none', edgecolors='red')
    ax.set_title('1D, mu=%s var=%s' % (mu, var))
plt.show()

fig = plt.figure(figsize=(15, 4))
for i, (mu, var) in enumerate([(0, 1), (0, 4), (3, 1)]):
    x1 = np.random.normal(0, x_std)
    x2 = np.random.normal(0, x_std)
    y = 2 * x1 + 3 * x2 + 1 + np.random.normal(mu, y_std * np.sqrt(var))
    top = np.argsort(leverage(np.column_stack([x1, x2])))[-10:]
    ax = fig.add_subplot(1, 3, i + 1, projection='3d')
    ax.scatter(x1, x2, y, c=types, s=10)
    ax.scatter(x1[top], x2[top], y[top], s=80, facecolors='none', edgecolors='red')
    ax.set_title('2D, mu=%s var=%s' % (mu, var))
plt.show()
# leverage depends only on x: points with high variance only on y are not marked

# Ex 2
X_train, X_test, y_train, y_test = generate_data_clusters(n_train=400, n_test=200, n_clusters=2,
                                                          n_features=2, contamination=0.1,
                                                          random_state=1)
for k in [5, 30]:
    model = KNN(contamination=0.1, n_neighbors=k)
    model.fit(X_train)
    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test)
    print('k =', k, 'BA train =', balanced_accuracy_score(y_train, y_train_pred),
          'BA test =', balanced_accuracy_score(y_test, y_test_pred))

    fig, axs = plt.subplots(2, 2, figsize=(10, 9))
    axs[0, 0].scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm', s=10)
    axs[0, 0].set_title('train - ground truth')
    axs[0, 1].scatter(X_train[:, 0], X_train[:, 1], c=y_train_pred, cmap='coolwarm', s=10)
    axs[0, 1].set_title('train - predicted')
    axs[1, 0].scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='coolwarm', s=10)
    axs[1, 0].set_title('test - ground truth')
    axs[1, 1].scatter(X_test[:, 0], X_test[:, 1], c=y_test_pred, cmap='coolwarm', s=10)
    axs[1, 1].set_title('test - predicted')
    fig.suptitle('KNN, k = %d' % k)
    plt.show()

# Ex 3
X, _ = make_blobs(n_samples=[200, 100], centers=[(-10, -10), (10, 10)], cluster_std=[2, 6], random_state=1)
for k in [5, 20]:
    knn = KNN(contamination=0.07, n_neighbors=k).fit(X)
    lof = LOF(contamination=0.07, n_neighbors=k).fit(X)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].scatter(X[:, 0], X[:, 1], c=knn.labels_, cmap='coolwarm', s=10)
    axs[0].set_title('KNN, k = %d' % k)
    axs[1].scatter(X[:, 0], X[:, 1], c=lof.labels_, cmap='coolwarm', s=10)
    axs[1].set_title('LOF, k = %d' % k)
    plt.show()
# KNN finds outliers mostly in the sparse cluster, LOF finds them in both clusters

# Ex 4
data = loadmat('cardio.mat')
X, y = data['X'], data['y'].ravel()
c = y.mean()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)
X_train, X_test = standardizer(X_train, X_test)

train_scores = []
test_scores = []
for k in range(30, 130, 10):
    model = KNN(contamination=c, n_neighbors=k)
    model.fit(X_train)
    print('k =', k, 'BA train =', balanced_accuracy_score(y_train, model.labels_),
          'BA test =', balanced_accuracy_score(y_test, model.predict(X_test)))
    train_scores.append(model.decision_scores_)
    test_scores.append(model.decision_function(X_test))

train_scores, test_scores = standardizer(np.array(train_scores).T, np.array(test_scores).T)

s_train = average(train_scores)
s_test = average(test_scores)
threshold = np.quantile(s_train, 1 - c)
print('average: BA train =', balanced_accuracy_score(y_train, s_train > threshold),
      'BA test =', balanced_accuracy_score(y_test, s_test > threshold))

s_train = maximization(train_scores)
s_test = maximization(test_scores)
threshold = np.quantile(s_train, 1 - c)
print('maximization: BA train =', balanced_accuracy_score(y_train, s_train > threshold),
      'BA test =', balanced_accuracy_score(y_test, s_test > threshold))
