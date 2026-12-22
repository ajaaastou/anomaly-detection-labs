import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import balanced_accuracy_score
from pyod.utils.utility import standardizer
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Ex 1
np.random.seed(1)
X = np.random.multivariate_normal([5, 10, 2], [[3, 2, 2], [2, 10, 1], [2, 1, 2]], size=500)
ax = plt.figure().add_subplot(projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=10)
plt.show()

Xc = X - X.mean(axis=0)                     # center
cov = Xc.T @ Xc / len(Xc)                   # covariance matrix
values, vectors = np.linalg.eigh(cov)       # EVD
order = np.argsort(values)[::-1]
values = values[order]
vectors = vectors[:, order]

ratio = values / values.sum()
plt.bar([1, 2, 3], ratio, label='individual')
plt.step([1, 2, 3], np.cumsum(ratio), where='mid', c='red', label='cumulative')
plt.legend()
plt.show()

Y = Xc @ vectors                            # projection in the new space
for pc in [2, 1]:                           # 3rd and then 2nd principal component
    dev = np.abs(Y[:, pc] - Y[:, pc].mean())
    labels = dev > np.quantile(dev, 0.9)
    ax = plt.figure().add_subplot(projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, cmap='coolwarm', s=10)
    ax.set_title('outliers on PC %d' % (pc + 1))
    plt.show()

score = np.sum(Y ** 2 / values, axis=1)    # normalized distance to the center
labels = score > np.quantile(score, 0.9)
ax = plt.figure().add_subplot(projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, cmap='coolwarm', s=10)
ax.set_title('outliers - normalized distance')
plt.show()

# Ex 2
data = loadmat('shuttle.mat')
X, y = data['X'], data['y'].ravel()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6, random_state=1)
X_train, X_test = standardizer(X_train, X_test)
c = y_train.mean()

pca = PCA(contamination=c)
pca.fit(X_train)
ratio = pca.explained_variance_ / pca.explained_variance_.sum()
plt.bar(range(1, len(ratio) + 1), ratio)
plt.step(range(1, len(ratio) + 1), np.cumsum(ratio), where='mid', c='red')
plt.show()
print('PCA BA train =', balanced_accuracy_score(y_train, pca.labels_))
print('PCA BA test =', balanced_accuracy_score(y_test, pca.predict(X_test)))

kpca = KPCA(contamination=c)
kpca.fit(X_train[:3000])                    # only 3000 points: KPCA needs a lot of memory
print('KPCA BA train =', balanced_accuracy_score(y_train, kpca.predict(X_train)))
print('KPCA BA test =', balanced_accuracy_score(y_test, kpca.predict(X_test)))


# Ex 3
class Autoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([layers.Dense(8, activation='relu'),
                                         layers.Dense(5, activation='relu'),
                                         layers.Dense(3, activation='relu')])
        self.decoder = keras.Sequential([layers.Dense(5, activation='relu'),
                                         layers.Dense(8, activation='relu'),
                                         layers.Dense(9, activation='sigmoid')])

    def call(self, x):
        return self.decoder(self.encoder(x))


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=1)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Autoencoder()
model.compile(optimizer='adam', loss='mse')
history = model.fit(X_train, X_train, epochs=100, batch_size=1024, validation_data=(X_test, X_test))
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='validation')
plt.legend()
plt.show()

err_train = np.mean((X_train - model.predict(X_train)) ** 2, axis=1)   # reconstruction error
err_test = np.mean((X_test - model.predict(X_test)) ** 2, axis=1)
threshold = np.quantile(err_train, 1 - y.mean())
print('BA train =', balanced_accuracy_score(y_train, err_train > threshold))
print('BA test =', balanced_accuracy_score(y_test, err_test > threshold))


# Ex 4
class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            layers.Conv2D(8, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2D(4, (3, 3), activation='relu', strides=2, padding='same')])
        self.decoder = keras.Sequential([
            layers.Conv2DTranspose(4, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2DTranspose(8, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')])

    def call(self, x):
        return self.decoder(self.encoder(x))


(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
x_train = (x_train / 255.0).reshape(-1, 28, 28, 1).astype('float32')
x_test = (x_test / 255.0).reshape(-1, 28, 28, 1).astype('float32')
x_train_noisy = tf.clip_by_value(x_train + 0.35 * tf.random.normal(x_train.shape), 0, 1).numpy()
x_test_noisy = tf.clip_by_value(x_test + 0.35 * tf.random.normal(x_test.shape), 0, 1).numpy()

for denoising in [False, True]:
    model = ConvAutoencoder()
    model.compile(optimizer='adam', loss='mse')
    if denoising:
        # denoising autoencoder: noisy images in, clean images out
        model.fit(x_train_noisy, x_train, epochs=10, batch_size=64, validation_data=(x_test_noisy, x_test))
    else:
        model.fit(x_train, x_train, epochs=10, batch_size=64, validation_data=(x_test, x_test))

        err_train = np.mean((x_train - model.predict(x_train)) ** 2, axis=(1, 2, 3))
        threshold = err_train.mean() + err_train.std()
        err_test = np.mean((x_test - model.predict(x_test)) ** 2, axis=(1, 2, 3))
        err_noisy = np.mean((x_test_noisy - model.predict(x_test_noisy)) ** 2, axis=(1, 2, 3))
        print('accuracy original images =', np.mean(err_test <= threshold))   # should be normal
        print('accuracy noisy images =', np.mean(err_noisy > threshold))      # should be anomalies

    rows = [x_test[:5], x_test_noisy[:5], model.predict(x_test[:5]), model.predict(x_test_noisy[:5])]
    fig, axs = plt.subplots(4, 5, figsize=(10, 8))
    for i in range(4):
        for j in range(5):
            axs[i, j].imshow(rows[i][j, :, :, 0], cmap='gray')
            axs[i, j].axis('off')
    fig.suptitle('Denoising autoencoder' if denoising else 'Autoencoder')
    plt.show()
