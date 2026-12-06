import numpy as np


def to_skew(vector):
    skew = np.zeros((3, 3))

    skew[0, 1] = -vector[2]
    skew[1, 0] = vector[2]
    skew[0, 2] = vector[1]
    skew[2, 0] = -vector[1]
    skew[1, 2] = -vector[0]
    skew[2, 1] = vector[0]

    return skew


def rot(angle, idx):
    eye = np.eye(3)
    axis = eye[idx]

    skew = to_skew(axis)

    return eye - np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def eccentric_from_true_anomaly(f, e):
    return 2 * np.atan(np.sqrt((1 - e) / (1 + e)) * np.tan(f / 2))


def true_from_eccentric_anomaly(E, e):
    return 2 * np.atan(np.sqrt((1 + e) / (1 - e)) * np.tan(E / 2))


def mean_from_eccentric_anomaly(E, e):
    return E - e * np.sin(E)


def eccentric_from_mean_anomaly(M, e):
    def f(E):
        return mean_from_eccentric_anomaly(E, e) - M

    def f_prime(E):
        return 1 - e * np.cos(E)

    E = M

    for _ in range(5):
        E += -f(E) / f_prime(E)

    return E


def radius_from_true_anomaly(p, e, f):
    return p / (1 + e * np.cos(f))


def radius_from_eccentric_anomaly(a, e, E):
    return a * (1 - e * np.cos(E))


def normalize_vct(v: np.ndarray):
    norm = np.linalg.norm(v)

    if norm <= 1e-12:
        return np.zeros_like(v)

    return v / norm


def orbital_elements_from_rv(
    r: np.ndarray,
    v: np.ndarray,
    mu: float,
) -> tuple[float, float, float, float, float, float]:
    """Classical orbital elements (a, e, inc, raan, aop, f) from ECI state."""
    r = np.asarray(r, dtype=float).reshape(3)
    v = np.asarray(v, dtype=float).reshape(3)

    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)
    if r_mag <= 1e-12:
        raise ValueError("position magnitude is zero")

    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)
    if h_mag <= 1e-12:
        raise ValueError("degenerate orbit: angular momentum is zero")

    k = np.array([0.0, 0.0, 1.0])
    n = np.cross(k, h)
    n_mag = np.linalg.norm(n)

    e_vec = np.cross(v, h) / mu - r / r_mag
    e = float(np.linalg.norm(e_vec))

    energy = v_mag**2 / 2 - mu / r_mag
    if abs(1 - e**2) < 1e-14:
        raise ValueError("parabolic orbit is not supported")
    a = float(-mu / (2 * energy))

    inc = float(np.arccos(np.clip(h[2] / h_mag, -1.0, 1.0)))
    raan = float(np.arctan2(n[1], n[0])) if n_mag > 1e-12 else 0.0

    if n_mag > 1e-12 and e > 1e-12:
        aop = float(
            np.arctan2(
                (np.cross(n, e_vec) @ h) / (n_mag * h_mag * e),
                (n @ e_vec) / (n_mag * e),
            )
        )
    elif e > 1e-12:
        # Equatorial: node line is undefined; periapsis longitude is arg. of periapsis.
        aop = float(np.arctan2(e_vec[1], e_vec[0]))
    else:
        aop = 0.0

    if e > 1e-12:
        f = float(
            np.arctan2(
                (np.cross(e_vec, r) @ h) / (e * r_mag * h_mag),
                (e_vec @ r) / (e * r_mag),
            )
        )
    elif n_mag > 1e-12:
        f = float(
            np.arctan2(
                (np.cross(n, r) @ h) / (n_mag * r_mag * h_mag),
                (n @ r) / (n_mag * r_mag),
            )
        )
    else:
        f = float(np.arctan2(r[1], r[0]))

    return a, e, inc, raan, aop, f
