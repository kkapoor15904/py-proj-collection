# %%
from dataclasses import dataclass, field

import numpy as np

from submissions.orbit_player.utils import (
    eccentric_from_true_anomaly,
    mean_from_eccentric_anomaly,
    orbital_elements_from_rv,
    radius_from_true_anomaly,
    rot,
    true_from_eccentric_anomaly,
)

MU = 398600.4415


@dataclass(frozen=True)
class OrbitTrajectory:
    """Orbit trajectory"""

    E: np.ndarray
    M: np.ndarray
    f: np.ndarray
    timestamps: np.ndarray
    r_P: np.ndarray
    v_P: np.ndarray
    r_E: np.ndarray
    v_E: np.ndarray
    circular: bool

    @property
    def r_apogee_P(self):
        if self.circular:
            return self.r_P[0]

        return self.r_P[np.argmax(np.linalg.norm(self.r_P, axis=1))]

    @property
    def r_apogee_E(self):
        if self.circular:
            return self.r_E[0]

        return self.r_E[np.argmax(np.linalg.norm(self.r_E, axis=1))]

    @property
    def r_perigee_P(self):
        if self.circular:
            return self.r_P[0]

        return self.r_P[np.argmin(np.linalg.norm(self.r_P, axis=1))]

    @property
    def r_perigee_E(self):
        if self.circular:
            return self.r_E[0]

        return self.r_E[np.argmin(np.linalg.norm(self.r_E, axis=1))]


@dataclass
class Orbit:
    """Orbit defined by a, e, f0 and orientation"""

    a: float
    e: float
    f0: float = 0.0
    inc: float = 0.0
    raan: float = 0.0
    aop: float = 0.0
    degrees: bool = True
    epoch_r_E: np.ndarray | None = field(default=None, repr=False, compare=False)
    epoch_e_E: np.ndarray | None = field(default=None, repr=False, compare=False)
    epoch_h_E: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.degrees:
            self.inc = np.deg2rad(self.inc)
            self.raan = np.deg2rad(self.raan)
            self.aop = np.deg2rad(self.aop)

    @property
    def T_EP(self) -> np.ndarray:
        """Perifocal to Inertial transformation matrix"""
        return (rot(self.aop, 2) @ rot(self.inc, 0) @ rot(self.raan, 2)).T

    @property
    def E0(self) -> float:
        """Initial eccentric anomaly"""
        return eccentric_from_true_anomaly(self.f0, self.e)

    @property
    def M0(self) -> float:
        """Initial mean anomaly"""
        return mean_from_eccentric_anomaly(self.E0, self.e)

    @property
    def p(self) -> float:
        """Orbit semi-latus rectum"""
        return self.a * (1 - self.e**2)

    @property
    def h_vct_inertial(self) -> np.ndarray:
        """Orbit angular momentum"""
        if self.epoch_h_E is not None:
            return self.epoch_h_E
        return self.T_EP @ np.array([0, 0, np.sqrt(MU * self.p)])

    @property
    def e_vct_inertial(self) -> np.ndarray:
        """Eccentricity (Laplace) vector; points toward periapsis with magnitude e."""
        if self.epoch_e_E is not None:
            return self.epoch_e_E
        return self.T_EP @ np.array([self.e, 0, 0])

    @property
    def p_vct_inertial(self) -> np.ndarray:
        return np.cross(self.h_vct_inertial, self.e_vct_inertial)

    @property
    def nodal_vct_inertial(self) -> np.ndarray:
        return np.array([np.cos(self.raan), np.sin(self.raan), 0])

    @property
    def ascending_node(self) -> np.ndarray:
        return (
            radius_from_true_anomaly(self.p, self.e, -self.aop)
            * self.nodal_vct_inertial
        )

    @property
    def descending_node(self) -> np.ndarray:
        return (
            -radius_from_true_anomaly(self.p, self.e, np.pi - self.aop)
            * self.nodal_vct_inertial
        )

    @property
    def b(self) -> float:
        """Semi-minor axis"""
        return np.sqrt(self.a * self.p)

    @property
    def n(self) -> float:
        """Orbit mean motion"""
        return np.sqrt(MU / self.a**3)

    @property
    def T(self) -> float:
        """Orbit period"""
        return 2 * np.pi / self.n

    def calculate_trajectory(self, num_points=1000):
        Es = np.linspace(self.E0, self.E0 + np.pi * 2, num_points)
        Ms = mean_from_eccentric_anomaly(Es, self.e)
        fs = true_from_eccentric_anomaly(Es, self.e)
        timestamps = (Ms - self.M0) / self.n

        r_vct_perifocal = np.column_stack(
            [
                self.a * (np.cos(Es) - self.e),
                self.b * np.sin(Es),
                np.zeros_like(Es),
            ]
        )  # (N, 3)
        dE_dt = self.n / (1 - self.e * np.cos(Es))  # (N,)
        v_vct_perifocal = (
            dE_dt
            * np.vstack(
                [
                    -self.a * np.sin(Es),
                    self.b * np.cos(Es),
                    np.zeros_like(Es),
                ]
            )
        ).T  # (N, 3)

        r_vct_inertial = r_vct_perifocal @ self.T_EP.T
        v_vct_inertial = v_vct_perifocal @ self.T_EP.T

        return OrbitTrajectory(
            E=Es,
            M=Ms,
            f=fs,
            timestamps=timestamps,
            r_E=r_vct_inertial,
            v_E=v_vct_inertial,
            r_P=r_vct_perifocal,
            v_P=v_vct_perifocal,
            circular=self.e == 0.0,
        )

    def apply_delta_v(self, r_P: np.ndarray, dv_H: np.ndarray):
        r_P = np.asarray(r_P, dtype=float).reshape(3)
        r_E = self.T_EP @ r_P

        f = float(np.arctan2(r_P[1], r_P[0]))

        vr = np.sqrt(MU / self.p) * self.e * np.sin(f)
        vt = np.sqrt(MU / self.p) * (1 + self.e * np.cos(f))
        v_H = np.array([vr, vt, 0.0])
        v_new_H = v_H + np.asarray(dv_H, dtype=float).reshape(3)

        # Hill frame is fixed to the pre-impulse orbit; new elements use post-impulse state.
        T_HE = self.T_EP @ rot(-f, 2)
        v_new_E = T_HE @ v_new_H

        h_E = np.cross(r_E, v_new_E)
        e_E = np.cross(v_new_E, h_E) / MU - r_E / np.linalg.norm(r_E)
        a_new, e_new, inc, raan, aop, f0 = orbital_elements_from_rv(r_E, v_new_E, MU)

        return Orbit(
            a=a_new,
            e=e_new,
            f0=f0,
            inc=inc,
            raan=raan,
            aop=aop,
            degrees=False,
            epoch_r_E=r_E.copy(),
            epoch_e_E=e_E,
            epoch_h_E=h_E,
        )


# %%
orbits: list[Orbit] = []

orbit1 = Orbit(a=10000, e=0.0, raan=0, inc=20)
orbits.append(orbit1)

tra1 = orbit1.calculate_trajectory()
dv1 = np.array([0, 2.0, -2.0])
orbit2 = orbit1.apply_delta_v(tra1.r_P[499], dv1)
orbits.append(orbit2)

# %%
