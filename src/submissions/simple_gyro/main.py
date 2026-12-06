# %%
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy.constants import g

# %%
# Common time step
dt = 1e-3


@njit
def rk4_step(f, t, y, dt=dt, *args):
    """
    Runge-Kutta 4th order integrator.

    Parameters
    ----------
    f : function
        The derivative function f(t, y, *args), returns dy/dt for time t and state y.
    t : float
        Current time.
    y : float or np.ndarray
        Current value of the state variable.
    dt : float, optional
        Time step.
    *args : tuple
        Additional arguments to pass to f.

    Returns
    -------
    y_next : float or np.ndarray
        Estimated value of y at t + dt.
    """
    k1 = f(t, y, *args)
    k2 = f(t + dt / 2, y + k1 * dt / 2, *args)
    k3 = f(t + dt / 2, y + k2 * dt / 2, *args)
    k4 = f(t + dt, y + k3 * dt, *args)

    return y + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6


@njit
def ang_rate_to_body_rate_mat(angles):
    # Angles arranged [alpha, theta, phi]
    # Build element-wise: nested lists of mixed int/float are not nopython-safe.
    mat = np.empty((3, 3), dtype=np.float64)
    alpha = angles[0]
    mat[0, 0] = 0.0
    mat[0, 1] = -np.sin(alpha)
    mat[0, 2] = 0.0
    mat[1, 0] = 1.0
    mat[1, 1] = 0.0
    mat[1, 2] = 0.0
    mat[2, 0] = 0.0
    mat[2, 1] = np.cos(alpha)
    mat[2, 2] = 1.0
    return mat


@njit
def J_com_tensor(mass, radius):
    J1 = 0.25 * mass * radius**2
    J2 = J1 * 2
    diag = np.empty(3, dtype=np.float64)
    diag[0] = J1
    diag[1] = J1
    diag[2] = J2
    result = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        result[i, i] = diag[i]
    return result


@njit
def derivative_fn(t, y, mass, radius, rod_length):
    # ROD IS CONSIDERED MASSLESS
    # All motion-vectors are in angled, rotating reference frame (rod-fixed frame)

    result = np.empty_like(y)
    # angles arranged [alpha, theta, phi]
    angles = y[0:3]
    # better to store body rates (p, q, r) than angular rates
    body_rates = y[3:6]

    # compute inertia tensor for a disc wrt. center of mass
    J_com = J_com_tensor(mass, radius)

    # compute parallax theorem const. for displacement = rod_length
    parallax_const = mass * rod_length**2
    # compute adjusted inertia tensor with parallax shift
    true_J = J_com.copy()
    true_J[0, 0] += parallax_const
    true_J[1, 1] += parallax_const

    # compute angular acceleration using Euler's Rotational Equations of Motion
    result[0:3] = np.linalg.solve(ang_rate_to_body_rate_mat(angles), body_rates)
    ang_mom = true_J @ body_rates
    # External force caused by weight of disc
    force = np.empty(3, dtype=np.float64)
    force[0] = mass * g * np.sin(angles[0])
    force[1] = 0.0
    force[2] = -mass * g * np.cos(angles[0])
    force_pos = np.empty(3, dtype=np.float64)
    force_pos[0] = 0.0
    force_pos[1] = 0.0
    force_pos[2] = rod_length
    moment = np.cross(force_pos, force)
    body_acc = np.linalg.solve(true_J, moment - np.cross(body_rates, ang_mom))

    result[3:6] = body_acc

    return result


# %%
@njit
def run_sim(t_max, mass, radius, rod_length, init_state, dt=dt):
    n = int(t_max / dt)
    times = np.empty(n + 1, dtype=np.float64)
    init_state = np.asarray(init_state, dtype=np.float64)
    ys = np.empty((n + 1, init_state.shape[0]), dtype=np.float64)
    times[0] = 0.0
    ys[0] = init_state

    for i in range(1, n + 1):
        times[i] = i * dt
        ys[i] = rk4_step(
            derivative_fn, times[i - 1], ys[i - 1], dt, mass, radius, rod_length
        )

    return times, ys


# %%
# Warmup
mass = 1.0
radius = 0.05
rod_length = 0.05
init_state = np.array([np.deg2rad(25.0), 0.0, 0.0, 0.0, 0.0, 5])

print("Warming up...")
run_sim(0.01, mass, radius, rod_length, init_state)

# %%
times, states = [], []

for i in range(10):
    t, s = run_sim(
        2.0,
        mass,
        radius,
        rod_length + i / 10,
        init_state,
    )
    times.append(t.copy())
    states.append(s.copy())

# %%
fig, axs = plt.subplots(1, 1)

for i, state in enumerate(states):
    axs.plot(times[0], state[:, 0], label=f"l = {rod_length + i / 10:.2f} m")
    axs.legend()


# Larger angular speeds reduce the period and extent of pivotal oscillation, considering no initial precession or oscillation
# Longer rods increase period of pivotal oscillation but reduce extent

# %%


def main() -> None:
    plt.show()
