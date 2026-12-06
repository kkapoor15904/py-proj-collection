from abc import ABC, abstractmethod
from dataclasses import dataclass

from CoolProp.CoolProp import PropsSI


@dataclass(frozen=True)
class ThermoState:
    p: float
    T: float
    h: float
    s: float
    x: float
    rho: float


tags = {"P": "p", "T": "T", "H": "h", "S": "s", "Q": "x", "D": "rho"}


class FluidProperties:
    def __init__(
        self,
        fluid: str = "Water",
    ) -> None:
        self.fluid = fluid

    def cp_at(self, p: float, T: float) -> float:
        return PropsSI("CPMASS", "T", T, "P", p, self.fluid)

    def _make_prop(self, p: float, input_label: str, input_val: float):
        values = {}
        for key, value in tags.items():
            values[value] = PropsSI(key, "P", p, input_label, input_val, self.fluid)

        return ThermoState(**values)

    def from_ph(self, p: float, h: float):
        return self._make_prop(p, "H", h)

    def from_ps(self, p: float, s: float):
        return self._make_prop(p, "S", s)

    def from_pT(self, p: float, T: float):
        return self._make_prop(p, "T", T)

    def from_px(self, p: float, x: float):
        return self._make_prop(p, "Q", x)


@dataclass
class ComponentOutput:
    W_dot: float
    Q_dot: float
    stream: FlowStream


@dataclass
class Component(ABC):
    @abstractmethod
    def run(self, inlet: FlowStream) -> ComponentOutput:
        pass


@dataclass
class FlowStream:
    fluid: FluidProperties
    m_dot: float
    state: ThermoState
    u: float = 0.0

    def _get_total_qty(self, symbol: str):
        return PropsSI(symbol, "H", self.h_total, "S", self.state.s, self.fluid.fluid)

    @property
    def cp(self):
        return PropsSI("CPmass", "T", self.state.T, "p", self.state.p, self.fluid.fluid)

    @property
    def R(self):
        return PropsSI("R", "T", self.state.T, "p", self.state.p, self.fluid.fluid)

    @property
    def kappa(self):
        return self.cp / (self.cp - self.R)

    @property
    def a(self):
        from math import sqrt

        return sqrt(self.kappa * self.R * self.state.T)

    @property
    def h_total(self):
        return self.state.h + 0.5 * self.u**2

    @property
    def T_total(self):
        return self._get_total_qty("T")

    @property
    def p_total(self):
        return self._get_total_qty("P")

    @property
    def rho_total(self):
        return self._get_total_qty("D")

    def convert(self, exp: float):
        mach_no = self.u / self.a

        return (1 + (self.kappa - 1) * 0.5 * mach_no**2) ** exp
