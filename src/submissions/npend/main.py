# %%
import numpy as np
import sympy as sp


def define_sys(n, mass, length):
    t = sp.Symbol("t", real=True)
    m, l, g = sp.symbols("m l g", positive=True)

    # angles
    theta = [sp.Function(f"theta_{i}")(t) for i in range(1, n + 1)]
    # angular velocities
    omega = [sp.diff(f_theta, t) for f_theta in theta]
    # angular accelerations
    alpha = [sp.diff(f_theta, t, 2) for f_theta in theta]

    # kinetic energies
    T = sp.Rational(1, 2) * sum((n - i) * omega[i] ** 2 for i in range(n))
    for i in range(n):
        for j in range(i + 1, n):
            T += omega[i] * omega[j] * (n - j) * sp.cos(theta[i] - theta[j])
    T *= m * l**2

    V = m * g * l * sum((n - i) * sp.cos(theta[i]) for i in range(n))
    L = T + V

    eqn_sys = [
        sp.diff(sp.diff(L, omega[i]), t) - sp.diff(L, theta[i]) for i in range(n)
    ]

    coeff_mat, rhs = sp.linear_eq_to_matrix(eqn_sys, alpha)

    variables = theta + omega
    params = {m: mass, l: length, g: 9.81}

    mat_as_fn = sp.lambdify(variables, coeff_mat.subs(params), "numpy")
    rhs_fn = sp.lambdify(variables, rhs.subs(params), "numpy")

    def state_derivative(t, y):
        args = tuple(y)
        M = np.asarray(mat_as_fn(*args), dtype=np.float64)  # mass matrix
        moment = np.asarray(rhs_fn(*args), dtype=np.float64).reshape(n)  # moment vector

        acc = np.linalg.solve(M, moment)  # acceleration (angular)

        return np.concat([y[n:], acc], dtype=np.float64)

    return state_derivative


import matplotlib.pyplot as pltp

# %%
from scipy.integrate import solve_ivp

# Define the system for 2 bodies
n = 3
mass = 0.5  # you can set mass and length as desired
length = 2.0
state_derivative = define_sys(n=n, mass=mass, length=length)

# Generate initial conditions for n = 10
# Start with all pendulums at pi/2 and zero angular velocity
y0 = np.zeros(2 * n, dtype=np.float64)
y0[:n] = np.pi / 2  # all theta_i = pi/2
y0[n:] = 0.0  # all omega_i = 0.0
t_max = 30.0
t_span = (0.0, t_max)

sol = solve_ivp(
    fun=state_derivative,
    t_span=t_span,
    y0=y0,
    t_eval=np.linspace(0.0, t_max, 1000),
    method="RK45",
    vectorized=False,
    rtol=1e-8,
    atol=1e-8,
)

# # Plot angular positions (theta) and velocities (omega) in two separate plots in one figure
# fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

# # Angular positions (theta)
# for i in range(n):
#     axs[0].plot(sol.t, sol.y[i], label=rf"$\theta_{i + 1}$")
# axs[0].set_ylabel("Angle (rad)")
# axs[0].set_title("Angular Positions")
# axs[0].legend()

# axs[0].grid()

# # Angular velocities (omega)
# for i in range(n):
#     axs[1].plot(sol.t, sol.y[n + i], label=rf"$\omega_{i + 1}$")
# axs[1].set_xlabel("Time (s)")
# axs[1].set_ylabel("Angular Velocity (rad/s)")
# axs[1].set_title("Angular Velocities")
# axs[1].legend()
# axs[1].grid()

# plt.tight_layout()
# plt.show()

# %%
import vispy.scene
from vispy import app
from vispy.color import Color
from vispy.scene import visuals
from vispy.visuals.transforms import MatrixTransform

# Prepare parameters and precompute positions for animation
fps = 60
trail_length = int(0.5 * fps)  # seconds of trail per mass
timesteps = sol.t
angles = sol.y[:n]  # shape (n, T)
# Physics frame: +x down, +y right, θ=0 along +x
x = np.zeros((n, len(timesteps)))
y = np.zeros((n, len(timesteps)))
for i in range(n):
    xi = np.zeros(len(timesteps))
    yi = np.zeros(len(timesteps))
    for j in range(i + 1):
        xi += length * np.cos(angles[j])
        yi += length * np.sin(angles[j])
    x[i] = xi
    y[i] = yi

def main() -> None:
    canvas = vispy.scene.SceneCanvas(
        keys="interactive", show=True, bgcolor="black", size=(800, 600)
    )
    view = canvas.central_widget.add_view()
    view.camera = "panzoom"
    view.camera.aspect = 1.0
    view.camera.rect = (-2.5, -2.5, 5, 5)

    # VisPy default: +X right, +Y up. Rotate −90° so +x_phys → down, +y_phys → right.
    frame_tf = MatrixTransform()
    frame_tf.rotate(-90, (0, 0, 1))

    rod_lines = []
    for i in range(n):
        rod = visuals.Line(color="white", width=2, method="gl")
        rod.transform = frame_tf
        view.add(rod)
        rod_lines.append(rod)

    mass_markers = []
    for i in range(n):
        marker = visuals.Markers()
        marker.transform = frame_tf
        marker.set_data(
            pos=np.array([[0, 0, 0]], dtype=np.float32), face_color="white", size=10
        )
        view.add(marker)
        mass_markers.append(marker)

    trail_lines = []
    for i in range(n):
        trail = visuals.Line(color=Color("white", alpha=0.7), width=1, connect="strip")
        trail.transform = frame_tf
        view.add(trail)
        trail_lines.append(trail)

    frames = len(timesteps)
    current_frame = 0

    def update(event):
        nonlocal current_frame
        t_ind = current_frame

        for i in range(n):
            if i == 0:
                x0, y0_ = 0.0, 0.0
            else:
                x0 = x[i - 1, t_ind]
                y0_ = y[i - 1, t_ind]
            x1 = x[i, t_ind]
            y1 = y[i, t_ind]
            rod_lines[i].set_data(np.array([[x0, y0_], [x1, y1]], dtype=np.float32))

            mass_markers[i].set_data(
                pos=np.array([[x1, y1, 0]], dtype=np.float32), face_color="white", size=16
            )

            trail_start = max(0, t_ind - trail_length + 1)
            trail_pts = np.stack(
                (x[i, trail_start : t_ind + 1], y[i, trail_start : t_ind + 1]), axis=1
            ).astype(np.float32)
            trail_lines[i].set_data(trail_pts)

        current_frame += 1
        if current_frame >= frames:
            current_frame = 0

    app.Timer(interval=1.0 / fps, connect=update, start=True)
    app.run()


if __name__ == "__main__":
    main()
