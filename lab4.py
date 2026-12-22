import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from pyod.utils.data import generate_data
from pyod.utils.utility import standardizer
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD

# Ex 1
X_train, X_test, y_train, y_test = generate_data(n_train=300, n_test=200, n_features=3,
                                                 contamination=0.15, random_state=1)
models = {'OCSVM linear': OCSVM(kernel='linear', contamination=0.15),
          'OCSVM rbf': OCSVM(kernel='rbf', contamination=0.15),
          'DeepSVDD': DeepSVDD(n_features=3, contamination=0.15, verbose=0)}

for name in models:
    model = models[name]
    model.fit(X_train)
    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test)
    print(name, 'BA =', balanced_accuracy_score(y_test, y_test_pred),
          'AUC =', roc_auc_score(y_test, model.decision_function(X_test)))

    fig = plt.figure(figsize=(12, 10))
    plots = [(X_train, y_train, 'train - ground truth'), (X_train, y_train_pred, 'train - predicted'),
             (X_test, y_test, 'test - ground truth'), (X_test, y_test_pred, 'test - predicted')]
    for i in range(4):
        X, labels, title = plots[i]
        ax = fig.add_subplot(2, 2, i + 1, projection='3d')
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, cmap='coolwarm', s=10)
        ax.set_title(title)
    fig.suptitle(name)
    plt.show()
# linear kernel: one hyperplane, it can't surround the data; rbf and DeepSVDD work much better

# Ex 2
data = loadmat('cardio.mat')
X, y = data['X'], data['y'].ravel()
y = -2 * y + 1                       # pyod labels -> sklearn labels (-1 = outlier, 1 = inlier)
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.4, random_state=1)
c = np.mean(y_train == -1)

params = {'ocsvm__kernel': ['linear', 'rbf', 'sigmoid'],
          'ocsvm__gamma': ['scale', 0.01, 0.1, 1],
          'ocsvm__nu': [0.05, c, 0.2, 0.5]}
pipe = Pipeline([('scaler', StandardScaler()), ('ocsvm', OneClassSVM())])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
grid = GridSearchCV(pipe, params, scoring='balanced_accuracy', cv=cv)
grid.fit(X_train, y_train)
print('best params:', grid.best_params_)
print('BA test:', grid.score(X_test, y_test))

# Ex 3
data = loadmat('shuttle.mat')
X, y = data['X'], data['y'].ravel()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=1)
X_train, X_test = standardizer(X_train, X_test)
c = y_train.mean()

models = {'OCSVM': OCSVM(contamination=c),
          'DeepSVDD [16, 8]': DeepSVDD(n_features=9, hidden_neurons=[16, 8], contamination=c, epochs=20, verbose=0),
          'DeepSVDD [64, 32]': DeepSVDD(n_features=9, hidden_neurons=[64, 32], contamination=c, epochs=20, verbose=0),
          'DeepSVDD [128, 64, 32]': DeepSVDD(n_features=9, hidden_neurons=[128, 64, 32], contamination=c, epochs=20, verbose=0)}
for name in models:
    models[name].fit(X_train)
    print(name, 'BA =', balanced_accuracy_score(y_test, models[name].predict(X_test)),
          'AUC =', roc_auc_score(y_test, models[name].decision_function(X_test)))
