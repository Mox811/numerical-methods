import numpy as np

def gauss_pivot(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    for k in range(n - 1):
        p = k + np.argmax(np.abs(A[k:, k]))
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x

A = np.array([[5., 1., -1.],
              [1., 6., 1.],
              [-1., 1., 7.]])
b = np.array([10., 12., 8.])

x = gauss_pivot(A, b)
x_np = np.linalg.solve(A, b)
r = b - A @ x
print("x (Гаусс) =", x)
print("x (numpy) =", x_np)
print("невязка r =", r, " ||r|| =", np.linalg.norm(r))
print("отн. погрешность относительно numpy:", np.linalg.norm(x - x_np) / np.linalg.norm(x_np))
print("cond(A) =", round(np.linalg.cond(A), 4))

b_eps = b + np.array([0.01, 0, 0])
x_eps = gauss_pivot(A, b_eps)
rel_b = np.linalg.norm(b_eps - b) / np.linalg.norm(b)
rel_x = np.linalg.norm(x_eps - x) / np.linalg.norm(x)
print(f"\nвозмущение b1 на 0.01: отн. изменение b {rel_b:.2e}, x {rel_x:.2e}, "
      f"оценка cond * rel_b = {np.linalg.cond(A) * rel_b:.2e}")
