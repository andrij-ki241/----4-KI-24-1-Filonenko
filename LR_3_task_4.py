import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)

regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)

y_pred = regr.predict(X_test)

print("Regression Coefficients:", regr.coef_)
print("Intercept:", regr.intercept_)
print("R2 score =", round(r2_score(y_test, y_pred), 2))
print("Mean absolute error =", round(mean_absolute_error(y_test, y_pred), 2))
print("Mean squared error =", round(mean_squared_error(y_test, y_pred), 2))

fig, ax = plt.subplots(figsize=(10, 7))

ax.scatter(y_test, y_pred, edgecolors=(0, 0, 0), color='skyblue', label='Predictions', alpha=0.7)

line_coords = [y.min(), y.max()]
ax.plot(line_coords, line_coords, 'r--', lw=3, label='Ideal Fit')

ax.set_xlabel('Measured', fontsize=12)
ax.set_ylabel('Predicted', fontsize=12)
plt.title("Diabetes Dataset: Measured vs Predicted Responses", fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()