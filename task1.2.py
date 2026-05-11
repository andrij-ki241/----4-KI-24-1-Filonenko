import numpy as np
import matplotlib.pyplot as plt

x = np.array([0.1, 0.3, 0.4, 0.6, 0.7])
y = np.array([3.2, 3.0, 1.0, 1.8, 1.9])

X_matrix = np.vander(x, increasing=True)
A = np.linalg.solve(X_matrix, y)

def poly_func(val, coeffs):
    return sum(c * (val ** i) for i, c in enumerate(coeffs))

points_to_check = [0.2, 0.5]
results = {p: poly_func(p, A) for p in points_to_check}

print("="*30)
print("МАТРИЦЯ ВАНДЕРМОНДА X:")
print(X_matrix)
print("\nКОЕФІЦІЄНТИ ПОЛІНОМА (a0...a4):")
for i, coef in enumerate(A):
    print(f"a{i} = {coef:.4f}")
print("-"*30)
for p, res in results.items():
    print(f"Значення при x = {p}: {res:.4f}")
print("="*30)

plt.figure(figsize=(10, 6))

x_plot = np.linspace(min(x) - 0.05, max(x) + 0.05, 500)
y_plot = [poly_func(val, A) for val in x_plot]

plt.plot(x_plot, y_plot, color='seagreen', linewidth=2, label='Інтерполяційний поліном $Q_4(x)$')

plt.scatter(x, y, color='firebrick', s=70, label='Вузли інтерполяції (табличні)', zorder=5)

plt.scatter(list(results.keys()), list(results.values()), 
            color='royalblue', marker='s', s=80, label='Проміжні точки (0.2 та 0.5)', zorder=6)

for p, res in results.items():
    plt.annotate(f'({p}; {res:.2f})', (p, res), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)

plt.title('Інтерполяція функції поліномом 4-го степеня', fontsize=14, fontweight='bold')
plt.xlabel('x', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='best', frameon=True, shadow=True)

plt.tight_layout()
plt.show()