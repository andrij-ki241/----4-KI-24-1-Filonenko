import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

X = np.array([6, 7, 8, 9, 10, 12]).reshape(-1, 1)
Y = np.array([2, 3, 3, 4, 6, 5])

model = LinearRegression()
model.fit(X, Y)

a = model.coef_[0]
b = model.intercept_

print(f"--- Результати розрахунків ---")
print(f"Параметр a (нахил): {a:.4f}")
print(f"Параметр b (зміщення): {b:.4f}")
print(f"Рівняння апроксимуючої прямої: y = {a:.2f}x + {b:.2f}")

plt.figure(figsize=(10, 6))

plt.scatter(X, Y, color='darkblue', s=80, label='Експериментальні точки', zorder=3)

X_range = np.linspace(X.min() - 1, X.max() + 1, 100).reshape(-1, 1)
Y_pred = model.predict(X_range)
plt.plot(X_range, Y_pred, color='crimson', linewidth=2, 
         label=f'Апроксимуюча пряма: y = {a:.2f}x + {b:.2f}')

plt.title('Апроксимація функції методом найменших квадратів', fontsize=14, fontweight='bold')
plt.xlabel('Величина X', fontsize=12)
plt.ylabel('Величина Y', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='upper left', frameon=True, shadow=True)

plt.xlim(X.min() - 0.5, X.max() + 0.5)
plt.ylim(Y.min() - 1, Y.max() + 1)

plt.tight_layout()
plt.show()