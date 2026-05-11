import pickle
import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt

input_file = 'data_regr_3.txt'

try:
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]
except FileNotFoundError:
    print(f"Помилка: Файл {input_file} не знайдено. Переконайся, що він у папці з кодом.")
    exit()

num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)

y_test_pred = regressor.predict(X_test)

plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='dodgerblue', edgecolors='black', label='Експериментальні дані')
plt.plot(X_test, y_test_pred, color='crimson', linewidth=3, label='Лінія регресії')

plt.title(f"Регресія однієї змінної (Варіант 3 / №8)", fontsize=14)
plt.xlabel("X", fontsize=12)
plt.ylabel("Y", fontsize=12)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.show()


print("="*35)
print("ПРОДУКТИВНІСТЬ ЛІНІЙНОГО РЕГРЕСОРА:")

y_true = y_test.flatten()
y_pred = y_test_pred.flatten()

print(f"Mean absolute error   = {sm.mean_absolute_error(y_true, y_pred):.2f}")
print(f"Mean squared error    = {sm.mean_squared_error(y_true, y_pred):.2f}")
print(f"Median absolute error = {sm.median_absolute_error(y_true, y_pred):.2f}")
print(f"Explain variance score = {sm.explained_variance_score(y_true, y_pred):.2f}")
print(f"R2 score              = {sm.r2_score(y_true, y_pred):.2f}")
print("="*35)