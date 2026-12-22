import numpy as np
import matplotlib.pyplot as plt
from pyod.utils.data import generate_data
from pyod.models.knn import KNN
from sklearn.metrics import confusion_matrix, roc_curve, balanced_accuracy_score

# Ex 1
X_train, X_test, y_train, y_test = generate_data(n_train=400, n_test=100, n_features=2,
                                                 contamination=0.1, random_state=1)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm')
plt.title('Ex 1 - red = outliers')
plt.show()

# Ex 2
model = KNN(contamination=0.1)
model.fit(X_train)
y_train_pred = model.labels_
y_test_pred = model.predict(X_test)

tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
print('TN =', tn, 'FP =', fp, 'FN =', fn, 'TP =', tp)
ba = (tp / (tp + fn) + tn / (tn + fp)) / 2
print('BA test =', ba)
print('BA train =', balanced_accuracy_score(y_train, y_train_pred))

fpr, tpr, _ = roc_curve(y_test, model.decision_function(X_test))
plt.plot(fpr, tpr)
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('Ex 2 - ROC curve')
plt.show()

for c in [0.05, 0.2, 0.3]:
    model = KNN(contamination=c)
    model.fit(X_train)
    print('contamination', c, 'BA test =', balanced_accuracy_score(y_test, model.predict(X_test)))

# Ex 3
X, y = generate_data(n_train=1000, n_features=1, contamination=0.1, train_only=True, random_state=1)
z = np.abs(X - X.mean()) / X.std()
threshold = np.quantile(z, 0.9)
y_pred = (z.ravel() > threshold).astype(int)
print('Ex 3 BA =', balanced_accuracy_score(y, y_pred))

# Ex 4
np.random.seed(1)
mu = np.array([1, 2, 3])
sigma = np.array([[2, 0.5, 0.3],
                  [0.5, 1, 0.2],
                  [0.3, 0.2, 1]])
L = np.linalg.cholesky(sigma)
x = np.random.randn(900, 3)
normal = x @ L.T + mu                                   # y = Lx + mu
outliers = np.random.uniform(-5, 9, size=(100, 3))
X = np.vstack([normal, outliers])
y = np.array([0] * 900 + [1] * 100)

L = np.linalg.cholesky(np.cov(X.T))
z = np.linalg.solve(L, (X - X.mean(axis=0)).T)          # multivariate z-score
z = np.linalg.norm(z, axis=0)
threshold = np.quantile(z, 0.9)
y_pred = (z > threshold).astype(int)
print('Ex 4 BA =', balanced_accuracy_score(y, y_pred))
