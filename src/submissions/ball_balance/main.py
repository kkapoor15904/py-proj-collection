# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import g

dt = 1e-2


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


def create_pid_controller(Kp, Ki, Kd, tau=0.1):
    A = np.array([[0, 0], [0, -1 / tau]])
    B = np.array([1, 1 / tau])
    C = np.array([Ki, Kd / tau])
    D = np.array([Kp + Kd / tau])

    return A, B, C, D


def create_state_space_equation(
    ball_mass,
    bar_mass,
    ball_radius,
    rod_length,
    rolling_friction_coeff,
    bearing_friction_coeff,
    resistance,
    inductance,
    torque_factor,
    back_emf_factor,
    ball_is_disc=False,
):
    # Only one inertial component required because rotations are planar
    # Inertia of ball calculation
    if ball_is_disc:
        J_o = 0.5 * ball_mass * ball_radius**2
    else:
        J_o = 2 / 5 * ball_mass * ball_radius**2

    # Inertia of bar
    J_b = bar_mass * rod_length**2 / 12

    # state = [current, ...ball displacement, ...ball rotation, ...bar rotation]

    def deriv_fn(t, y, u):
        current = y[0]
        r = y[1]
        v = y[2]
        # omega = y[3]  # ball rotation speed (phi_dot)
        theta = y[4]
        theta_dot = y[5]

        result = np.empty_like(y)
        # rate of change of current
        result[0] = (
            u - resistance * current - back_emf_factor * theta_dot
        ) / inductance

        result[1] = v

        val = 2 * v * theta_dot + g * np.cos(theta)
        theta_ddot = (
            # ! uncomment current for control system analysis
            # torque_factor * current
            -bearing_friction_coeff * theta_dot - ball_mass * r * val
        ) / (J_b + ball_mass * r**2)

        normal_force = (r * theta_ddot + val) * ball_mass

        result[5] = theta_ddot

        result[2] = (
            r * theta_dot**2
            + rolling_friction_coeff * normal_force / ball_mass
            - g * np.sin(theta)
        )

        result[3] = rolling_friction_coeff * normal_force * ball_radius / J_o

        return result

    return deriv_fn


# %%
# Physics test
# create a dict of all the args of create_state_space_equation
kwargs = {
    "ball_mass": 0.02,
    "bar_mass": 2,
    "ball_radius": 0.01,
    "rod_length": 1,
    "resistance": 0.02,
    "back_emf_factor": 0.64,
    "inductance": 8e-3,
    "torque_factor": 0.64,
    "bearing_friction_coeff": 0.4,
    "rolling_friction_coeff": 0.3,
}

state_space_dot = create_state_space_equation(**kwargs)

times = np.arange(0, 5 + dt, dt)
# state = [current, r, v, omega, theta, theta_dot]
state0 = np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0])  # slight offset
states = np.empty((times.size, state0.size))
states[0] = state0

for i in range(times.size - 1):
    # t = times[i]
    states[i + 1] = rk4_step(state_space_dot, times[i], states[i], dt, 0.0)

    if abs(states[i + 1, 1]) > kwargs["rod_length"] / 2:
        break

# %%


max_idx = int(0.8 / dt)
times2 = times[:max_idx]
currents = states[:, 0]
pos = states[:, 1]
# states[:, 3] = (states[:, 3] + np.pi) % (2 * np.pi) - np.pi

# plt.plot(times, currents)
fig, axs = plt.subplots(2, 1)


axs[0].plot(times2, pos[:max_idx])

axs[1].plot(times2, (states[:, 3])[:max_idx])
# %%


def main() -> None:
    plt.show()
