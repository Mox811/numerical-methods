import numpy as np
import matplotlib.pyplot as plt

def lagrange(x_nodes, y_nodes, x):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result


def divided_differences(x_nodes, y_nodes):
    c = np.array(y_nodes, dtype=float)
    n = len(c)
    for j in range(1, n):
        c[j:] = (c[j:] - c[j - 1:-1]) / (x_nodes[j:] - x_nodes[:n - j])
    return c

def newton_poly(x_nodes, c, x):
    result = c[-1]
    for k in range(len(c) - 2, -1, -1):
        result = result * (x - x_nodes[k]) + c[k]
    return result

x_table = np.array([0., 1., 2., 3.])
y_table = np.array([1., 2., 0., 4.])
x0 = 1.5

c = divided_differences(x_table, y_table)
lag = lagrange(x_table, y_table, x0)
nwt = newton_poly(x_table, c, x0)
print("разделённые разности:", c)
print("коэффициенты многочлена:", np.round(np.polyfit(x_table, y_table, 3), 6))
print(f"Лагранж P(1.5) = {lag:.6f}")
print(f"Ньютон  P(1.5) = {nwt:.6f}")
print(f"разница = {abs(lag - nwt):.2e}")

y_pert = y_table + np.array([0, 0, 0.01, 0])
print(f"\nвозмущение y(2) на 0.01: P(1.5) = {lagrange(x_table, y_pert, x0):.6f}, "
      f"изменение {abs(lagrange(x_table, y_pert, x0) - lag):.6f}")

x_dense = np.linspace(0, 3, 200)
plt.plot(x_dense, [lagrange(x_table, y_table, x) for x in x_dense], 'b-', lw=2, label='Лагранж')
plt.plot(x_dense, [newton_poly(x_table, c, x) for x in x_dense], 'r--', label='Ньютон')
plt.plot(x_table, y_table, 'ko', label='узлы')
plt.plot(x0, lag, 'gs', label='x = 1.5')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция: Лагранж и Ньютон')
plt.show()
