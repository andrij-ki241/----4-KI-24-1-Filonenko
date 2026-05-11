import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

m = 100
X = np.linspace(-3, 3, m).reshape(-1, 1)
y = 2 * np.sin(X).ravel() + np.random.uniform(-0.5, 0.5, m)

lin_reg = LinearRegression()
lin_reg.fit(X, y)

poly_features = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly_features.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)

y_lin_pred = lin_reg.predict(X)
y_poly_pred = poly_reg.predict(X_poly)

print("--- Показники якості (дані синусоїди) ---")
print(f"R2 score лінійної регресії: {r2_score(y, y_lin_pred):.4f}")
print(f"R2 score поліноміальної регресії (ступінь 3): {r2_score(y, y_poly_pred):.4f}")

plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='gray', s=20, alpha=0.6, label='Дані синусоїди з шумом')

X_plot = np.linspace(-3, 3, 200).reshape(-1, 1)
plt.plot(X_plot, lin_reg.predict(X_plot), "r-", linewidth=2, label='Лінійна модель')
plt.plot(X_plot, poly_reg.predict(poly_features.transform(X_plot)), "g-", linewidth=3, label='Поліноміальна модель (ступінь 3)')

plt.xlabel("X")
plt.ylabel("y")
plt.title("Порівняння лінійної та поліноміальної регресії")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()