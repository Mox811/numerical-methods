import numpy as np

def f(x):
    return np.exp(x) - 3 * x

def df(x):
    return np.exp(x) - 3

def newton(x0, eps=1e-6, max_iter=50, show=True):
    x = x0
    if show:
        print(" k |      x_k       |   f(x_k)    | |x_k - x_k-1|")
        print(f" 0 | {x:>14.10f} | {f(x):>11.2e} |")
    for k in range(1, max_iter + 1):
        x_new = x - f(x) / df(x)
        if show:
            print(f"{k:>2} | {x_new:>14.10f} | {f(x_new):>11.2e} | {abs(x_new - x):.2e}")
        if abs(x_new - x) < eps:
            return x_new, k
        x = x_new
    return x, max_iter

x, k = newton(0.5)
exact = newton(0.5, 1e-15, show=False)[0]
abs_err = abs(x - exact)
print(f"\nкорень x = {x:.10f} за {k} итераций")
print(f"абс. погрешность {abs_err:.2e}, отн. {abs_err / exact:.2e}, невязка |f(x)| = {abs(f(x)):.2e}")

print("\nЧувствительность к x0:")
for x0 in [0.0, 0.5, 0.9, 1.0, 1.05]:
    root, k = newton(x0, show=False)
    print(f"x0 = {x0:<5}: f'(x0) = {df(x0):>7.4f}, корень {root:.6f}, итераций {k}")
print("f'(x) = 0 при x = ln 3 =", round(np.log(3), 4))
