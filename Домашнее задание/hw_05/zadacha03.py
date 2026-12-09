import math


def newton(f, df, x0, eps=1e-12, max_iter=100):
    """
    Метод Ньютона (касательных).
    Возвращает: (корень, журнал, статус)
    """
    journal = []
    x = x0
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            return x, journal, "zero_derivative"
        x_new = x - fx / dfx
        journal.append({
            "iter": k,
            "x": x,
            "f(x)": fx,
            "f'(x)": dfx,
            "x_new": x_new,
            "step": abs(x_new - x),
        })
        if abs(x_new - x) < eps or abs(fx) < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"


def secant(f, x0, x1, eps=1e-12, max_iter=100):
    """
    Метод секущих.
    Возвращает: (корень, журнал, статус)
    """
    journal = []
    x_prev, x_curr = x0, x1
    f_prev, f_curr = f(x_prev), f(x_curr)

    for k in range(1, max_iter + 1):
        if f_curr - f_prev == 0:
            return x_curr, journal, "zero_denominator"
        x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        journal.append({
            "iter": k,
            "x_prev": x_prev,
            "x_curr": x_curr,
            "f_curr": f_curr,
            "x_new": x_new,
            "step": abs(x_new - x_curr),
        })
        if abs(x_new - x_curr) < eps or abs(f_curr) < eps:
            return x_new, journal, "ok"
        x_prev, f_prev = x_curr, f_curr
        x_curr = x_new
        f_curr = f(x_curr)
    return x_curr, journal, "max_iter"


def bisection(f, a, b, eps=1e-12, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("Нет смены знака")
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        if fc == 0 or (b - a) < eps:
            return c, k
        if fa * fc < 0:
            b = c
        else:
            a = c
            fa = fc
    return c, k


# Задача 3. f(x) = cos x − kx
eps = 1e-10
print("#" * 70)
print("# Задача 3. f(x) = cos x − kx")
print("#" * 70)


def make_f(k):
    return (lambda x: math.cos(x) - k*x), (lambda x: -math.sin(x) - k)


# 1. k = 0.5, три метода на [0, 2]
f3, df3 = make_f(0.5)
print(f"k = 0.5: f(0) = {f3(0):.3f}, f(2) = {f3(2):.3f}  → корень на [0, 2]")
root_b3, n_b3 = bisection(f3, 0, 2, eps=eps)
root_n3, jn3, _ = newton(f3, df3, x0=0, eps=eps)
root_s3, js3, _ = secant(f3, x0=0, x1=2, eps=eps)

print(f"\n{'Метод':<12} | {'Корень':<20} | {'Итераций':>10}")
print("-" * 48)
print(f"{'Бисекция':<12} | {root_b3:<20.12f} | {n_b3:>10}")
print(f"{'Секущие':<12} | {root_s3:<20.12f} | {len(js3):>10}")
print(f"{'Ньютон':<12} | {root_n3:<20.12f} | {len(jn3):>10}")

# 2. Ньютон для разных k
print(f"\n{'k':<5} | {'Корень':<20} | {'Итераций Ньютона':>16}")
print("-" * 48)
for k in [0.5, 1, 2, 5]:
    f, df = make_f(k)
    root, journal, _ = newton(f, df, x0=0, eps=eps)
    print(f"{k:<5} | {root:<20.12f} | {len(journal):>16}")

# 3. Ньютон для k = 0.5 с разной точностью
exact, _, _ = newton(f3, df3, x0=0, eps=1e-15)   # эталонный корень
print(f"\n{'eps':<8} | {'Итераций':>10} | {'Фактическая ошибка':>20}")
print("-" * 46)
for e in [1e-4, 1e-8, 1e-12]:
    root, journal, _ = newton(f3, df3, x0=0, eps=e)
    print(f"{e:<8.0e} | {len(journal):>10} | {abs(root - exact):>20.2e}")
