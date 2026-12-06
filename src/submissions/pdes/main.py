# %%
import matplotlib.pyplot as plt
import numpy as np


def rk4_step(f, t, y, dt, *args):
    k1 = f(t, y, *args)
    k2 = f(t + dt / 2, y + k1 * dt / 2, *args)
    k3 = f(t + dt / 2, y + k2 * dt / 2, *args)
    k4 = f(t + dt, y + k3 * dt, *args)

    return y + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6


# %%


def dT_dt(t, T, A, b, alpha, dx):
    return alpha / dx**2 * (A @ T + b)


# %%
L = 1.0
N_int = 100
dx = L / (N_int + 1)
alpha = 0.5
dt = dx**2 / (2 * alpha)
Tbc = 200.0
A = np.eye(N_int) * -2
A[0, 1] = A[-1, -2] = 1
for i in range(1, N_int - 1):
    A[i, i - 1] = A[i, i + 1] = 1
b = np.zeros(N_int)
b[0] = Tbc
b[-1] = 0.0

times = np.arange(0, 10.0, dt)
states_int = np.empty((times.size + 1, N_int))
states_int[0] = np.zeros(N_int)

for i in range(times.size):
    states_int[i + 1] = rk4_step(dT_dt, times[i], states_int[i], dt, A, b, alpha, dx)
# %%
states = np.empty((times.size + 1, N_int + 2))
states[:, 0] = b[0]
states[:, -1] = b[-1]
states[:, 1:-1] = states_int

# %%
x = np.linspace(0, L, N_int + 2)
plt.plot(x, states[::1000].T)
# %%


def main() -> None:
    plt.show()
