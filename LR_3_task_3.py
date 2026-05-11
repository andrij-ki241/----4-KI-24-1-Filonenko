import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.preprocessing import PolynomialFeatures

input_file = 'data_multivar_regr.txt'

try:
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]
except FileNotFoundError:
    print(f"Помилка: Файл {input_file} не знайдено.")
    exit()

num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

linear_regressor = linear_model.LinearRegression()
linear_regressor.fit(X_train, y_train)

y_test_pred = linear_regressor.predict(X_test)

print("--- Linear Regressor Performance ---")
print(f"Mean absolute error    = {sm.mean_absolute_error(y_test.flatten(), y_test_pred.flatten()):.2f}")
print(f"Mean squared error     = {sm.mean_squared_error(y_test, y_test_pred):.2f}")
print(f"R2 score               = {sm.r2_score(y_test, y_test_pred):.2f}")

polynomial = PolynomialFeatures(degree=10)
X_train_transformed = polynomial.fit_transform(X_train)

poly_linear_model = linear_model.LinearRegression()
poly_linear_model.fit(X_train_transformed, y_train)

datapoint = np.array([[7.75, 6.35, 5.56]])

linear_pred = linear_regressor.predict(datapoint)

poly_datapoint = polynomial.transform(datapoint)
poly_pred = poly_linear_model.predict(poly_datapoint)

print(f"Linear regression prediction     : {linear_pred[0]:.4f}")
print(f"Polynomial regression prediction : {poly_pred[0]:.4f}")