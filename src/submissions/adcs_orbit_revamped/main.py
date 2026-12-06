# %%
import numpy as np

DTYPE = np.float64


def rk4_step(f, t, y, dt, *args):
    k1 = f(t, y, *args)
    k2 = f(t + dt / 2, y + k1 * dt / 2, *args)
    k3 = f(t + dt / 2, y + k2 * dt / 2, *args)
    k4 = f(t + dt, y + k3 * dt, *args)

    return y + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6


def safe_norm(vct, power=1):
    vct = np.asarray(vct).astype(DTYPE)
    norm = np.linalg.norm(vct)

    return vct / (norm**power) if norm > 1e-12 else np.zeros_like(vct)


EYE = np.eye(3).astype(DTYPE)


def to_skew_mat(v):
    result = np.empty_like(EYE)

    for i in range(3):
        result[i, i] = 0.0

    result[1, 0] = v[2]
    result[0, 1] = -v[2]
    result[2, 0] = -v[1]
    result[0, 2] = v[1]
    result[2, 1] = v[0]
    result[1, 2] = -v[0]

    return result


def from_skew(skew_mat):
    result = np.empty(3)

    result[0] = skew_mat[2, 1]
    result[1] = skew_mat[0, 2]
    result[2] = skew_mat[1, 0]

    return result


def rot(angle, ax_idx):
    """
    # Implicit rotation matrix (Rodriguez's Formula)
    Used to rotate reference systems.
    """
    axis = EYE[ax_idx]
    skew = to_skew_mat(axis)

    return EYE - np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def rot_rate(angle, angular_rate, ax_idx):
    axis = EYE[ax_idx]
    skew = to_skew_mat(axis)

    return (-np.cos(angle) * skew + np.sin(angle) * (skew @ skew)) * angular_rate


def get_orbit_points(a, e, angles, n=1000):
    """
    Return coordinates of orbit in inertial coordinates.

    Args:
        `a` (`float`): Semi-major axis
        `e` (`float`): Eccentricity
        `angles` (`tuple[float, float, float]`): (RAAN, INC, AOP)
        `n` (`int`): number of points
    """
    # Define points along orbit in orbital plane
    theta = np.linspace(0.0, 2 * np.pi, n)
    radii = a * (1 - e**2) / (1 + e * np.cos(theta))

    # Perifocal coordinates
    x_plane = radii * np.cos(theta)
    y_plane = radii * np.sin(theta)
    z_plane = radii * np.zeros_like(theta)

    r_plane = np.vstack([x_plane, y_plane, z_plane])  # (3, n)

    raan, inc, aop = angles

    # Perifocal -> Inertial rotation
    inv_rot = rot(raan, 2).T @ rot(inc, 0).T @ rot(aop, 2).T  # (3, 3)
    # Run matrix operation
    r_inertial = inv_rot @ r_plane  # (3, n)

    return r_inertial


# def get_spacecraft_props(m, l, rho):
#     # Spacecraft modeled as a cube with mass m, side length l, and density rho
#     # Principal moment of inertia
#     J_p = m * l**2 / 6

#     JJ = np.empty_like(EYE)

#     for i in range(3):
#         JJ[i, i] = J_p


#     return {
#         "inertia_matrix": JJ,
#         "mass": m,
#     }

# reference system transformation

OMEGA_E = np.pi * 2 / (24 * 3600)
OMEGA_IE_E = OMEGA_E * EYE[2]
R_EARTH = 6371e3  # m


def inertial_to_earth(t):
    # Rotation around the inertial z-axis
    return rot(OMEGA_E * t, 2)


def cartesian_to_wgs(cartesian_coords, R=0.0):
    # Radius is initialized to 0.0 to avoid redundancy
    cartesian_coords = np.asarray(cartesian_coords)
    coords_2d = np.atleast_2d(cartesian_coords).reshape(3, -1)

    hyp = np.hypot(coords_2d[1], coords_2d[0])
    lon = np.atan2(coords_2d[2], hyp)
    lat = np.atan2(coords_2d[1], coords_2d[0])
    alt = np.linalg.norm(coords_2d, axis=1) - R

    if cartesian_coords.ndim == 1:
        return np.array([lon[0], lat[0], alt[0]])
    else:
        return np.vstack([lon, lat, alt])


def cartesian_to_wgs_rate(cartesian_coords, cartesian_vel, R=0.0):
    """
    Computes the time derivative of WGS coordinates [lon, lat, alt] given
    cartesian coordinates and velocity vectors in ECEF or inertial frame.

    Args:
        cartesian_coords: np.ndarray, shape (3,) position vector [x, y, z]
        cartesian_vel: np.ndarray, shape (3,) velocity vector [vx, vy, vz]
        R: float, reference radius for altitude (default 0.0)
    Returns:
        d_wgs: np.ndarray, shape (3,) time derivative [d_lon/dt, d_lat/dt, d_alt/dt]
    """
    cartesian_coords = np.asarray(cartesian_coords).reshape(3)
    cartesian_vel = np.asarray(cartesian_vel).reshape(3)
    x, y, z = cartesian_coords
    vx, vy, vz = cartesian_vel

    r_xy = np.hypot(x, y)
    r = np.linalg.norm(cartesian_coords)

    # Longitude rate: d(lon)/dt = (x vy - y vx) / (x^2 + y^2)
    # Avoid division by zero if x = y = 0
    if r_xy == 0:
        d_lon = 0.0
    else:
        d_lon = (x * vy - y * vx) / (r_xy**2)

    # Latitude rate: d(lat)/dt = (vx * y - vy * x) / (r_xy^2)
    if r_xy == 0:
        d_lat = 0.0
    else:
        d_lat = (vx * y - vy * x) / (r_xy**2)

    # Altitude rate: d(alt)/dt = (x vx + y vy + z vz) / r
    if r == 0:
        d_alt = 0.0
    else:
        d_alt = (x * vx + y * vy + z * vz) / r

    return np.array([d_lon, d_lat, d_alt])


def earth_to_ned(wgs_coords):
    wgs_coords = np.asarray(wgs_coords)  # [lat, lon, alt]
    return rot(-(np.pi / 2 + wgs_coords[1]), 1) @ rot(wgs_coords[0], 2)


def earth_to_ned_rate(wgs_coords, wgs_rate):
    wgs_coords = np.asarray(wgs_coords)  # [lat, lon, alt]

    rotA = rot(wgs_coords[0], 2)
    rotA_rate = rot_rate(wgs_coords[0], wgs_rate[0], 2)
    rotB = rot(-(np.pi / 2 + wgs_coords[1]), 1)
    rotB_rate = rot_rate(-(np.pi / 2 + wgs_coords[1]), -wgs_rate[1], 1)

    return rotB_rate @ rotA + rotB @ rotA_rate


def ned_to_body(attitude_q):
    # attitude_q is assumed to be a quaternion [w, x, y, z] (scalar-first)
    # Convert to [x, y, z, w] for scipy
    from scipy.spatial.transform import Rotation as R

    attitude_q = np.asarray(attitude_q)
    quat_xyzw = np.array([attitude_q[1], attitude_q[2], attitude_q[3], attitude_q[0]])
    rotmat = R.from_quat(quat_xyzw).as_matrix()
    return rotmat


def attitude_quat_rate(attitude_q, omega_body_ned):
    """
    Compute the time derivative of the attitude quaternion given the current attitude quaternion
    and the body angular velocity (in the NED/body frame).

    Parameters
    ----------
    attitude_q : array-like, shape (4,)
        Current quaternion [w, x, y, z] (scalar first).
    omega_body_ned : array-like, shape (3,)
        Angular velocity vector in the body frame (NED-based), [p, q, r] in rad/s.

    Returns
    -------
    dqdt : np.ndarray, shape (4,)
        Time derivative of quaternion [w, x, y, z] (scalar first).
    """
    attitude_q = np.asarray(attitude_q)
    omega = np.asarray(omega_body_ned)
    # Quaternion should be [w, x, y, z]
    w, x, y, z = attitude_q

    # Construct the quaternion multiplication matrix for omega
    # q_dot = 0.5 * q ⊗ [0, omega]
    # where ⊗ is quaternion multiplication

    # Quaternion multiplication (Hamilton Product):
    # If q = [q0, q1, q2, q3] and p = [p0, p1, p2, p3]:
    # q*p = [ q0*p0 - q1*p1 - q2*p2 - q3*p3,
    #         q0*p1 + q1*p0 + q2*p3 - q3*p2,
    #         q0*p2 - q1*p3 + q2*p0 + q3*p1,
    #         q0*p3 + q1*p2 - q2*p1 + q3*p0 ]
    # Here, p = [0, omega_x, omega_y, omega_z]

    omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
    dqdt = 0.5 * np.array(
        [
            -x * omega[0] - y * omega[1] - z * omega[2],
            w * omega[0] + y * omega[2] - z * omega[1],
            w * omega[1] - x * omega[2] + z * omega[0],
            w * omega[2] + x * omega[1] - y * omega[0],
        ]
    )
    return dqdt


def get_spacecraft_state_space_derivative(
    m_wheel,
    m_craft,
    l_craft,
    r_wheel,
    inductance,
    resistance,
    torque_factor,
    back_emf_factor,
    friction_factor,
):
    # Moments of inertia for the reaction wheels and the spacecraft
    J_wheel = 0.5 * m_wheel * r_wheel**2
    J_body = m_craft * l_craft**2 / 6

    # Create inertia tensor with respect to body-fixed frame
    JJ_body = np.empty_like(EYE)
    for i in range(3):
        JJ_body[i, i] = J_body

    # state space looks like:
    # [...position, ...inertial_vel, ...axial currents, ...body-fixed wheel angular vel., ...body rate (body-fixed coords), ...attitude quaternion]

    def derivative_fn(t, y, grav_param, pwm_voltage_vct):
        r_inertial = y[0:3]
        v_inertial = y[3:6]
        currents = y[6:9]
        omega_bw_b = y[9:12]  # angular speed of wheels relative to body
        omega_ib_b = y[12:15]  # inertial body rate
        attitude_q = y[15:19]  # attitude quaternion

        result = np.empty_like(y)

        # positional derivative
        result[0:3] = v_inertial
        result[3:6] = -grav_param * safe_norm(r_inertial, 3)

        # current coupling equation
        result[6:9] = (
            pwm_voltage_vct - currents * resistance - back_emf_factor * omega_bw_b
        ) / inductance
        motor_torque = torque_factor * currents - friction_factor * omega_bw_b

        # rigid body equations (Euler equations)
        # for J_wheel, every diagonal entry is the same because every wheel spins about the same axis
        H_b = (JJ_body + J_wheel) @ omega_ib_b + J_wheel * omega_bw_b
        omega_ib_b_dot = np.linalg.solve(
            JJ_body + 2 * J_wheel,
            motor_torque + np.cross(omega_ib_b, H_b),
        )
        omega_bw_b_dot = motor_torque / J_wheel

        T_ei = inertial_to_earth(
            t
        )  # transformation matrix for I (inertial) -> E (ECEF)
        r_e = T_ei @ r_inertial  # position in ECEF coordinates
        v_e_e = (T_ei @ v_inertial) - np.cross(
            OMEGA_IE_E, r_e
        )  # velocity measured relative to ECEF in ECEF coordinates
        wgs_coords = cartesian_to_wgs(r_e)  # ECEF to WGS coordinates
        wgs_rate = cartesian_to_wgs_rate(r_e, v_e_e)  # ECEF to WGS coordinate rates
        T_oe = earth_to_ned(wgs_coords)  # transformation matrix for E (ECEF) -> O (NED)
        T_oe_dot = earth_to_ned_rate(
            wgs_coords, wgs_rate
        )  # transformation rate for E -> O
        T_bo = ned_to_body(attitude_q)
        omega_eo_e = -from_skew(
            T_oe.T @ T_oe_dot
        )  # relative angular velocity vct. b/w of E relative to O in ECEF coordinates

        T_be = T_bo @ T_oe
        omega_ie_b = T_be @ OMEGA_IE_E
        omega_eo_b = T_be @ omega_eo_e

        omega_ob_b = omega_ib_b - (omega_ie_b + omega_eo_b)
        result[15:19] = attitude_quat_rate(attitude_q, omega_ob_b)


def main() -> None:
    """Module runs its setup at import time; hook for console script / ``-m``."""
