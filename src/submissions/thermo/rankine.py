# %%
from dataclasses import dataclass

import numpy as np
from CoolProp.CoolProp import PropsSI
from submissions.thermo.utils import Component, ComponentOutput, FlowStream, FluidProperties


@dataclass
class Pump(Component):
    efficiency: float
    p_out: float

    def __post_init__(self):
        assert 0 < self.efficiency <= 1, (
            "Efficiency must be non-negative and less than or equal to 1."
        )

    def run(self, inlet: FlowStream) -> ComponentOutput:
        fluid = inlet.fluid
        ideal = fluid.from_ps(p=self.p_out, s=inlet.state.s)
        dhs = ideal.h - inlet.state.h
        dh = dhs / self.efficiency

        state = fluid.from_ph(p=self.p_out, h=dh + inlet.state.h)
        stream = FlowStream(fluid=fluid, m_dot=inlet.m_dot, state=state)

        return ComponentOutput(W_dot=dh * inlet.m_dot, Q_dot=0.0, stream=stream)


@dataclass
class Boiler(Component):
    T_out: float

    def run(self, inlet: FlowStream) -> ComponentOutput:
        fluid = inlet.fluid
        state = fluid.from_pT(p=inlet.state.p, T=self.T_out)
        stream = FlowStream(fluid=fluid, m_dot=inlet.m_dot, state=state)
        dh = state.h - inlet.state.h

        return ComponentOutput(W_dot=0.0, Q_dot=dh * inlet.m_dot, stream=stream)


@dataclass
class Turbine(Component):
    efficiency: float
    p_out: float

    def __post_init__(self):
        assert 0 < self.efficiency <= 1, (
            "Efficiency must be non-negative and less than or equal to 1."
        )

    def run(self, inlet: FlowStream) -> ComponentOutput:
        fluid = inlet.fluid
        ideal = fluid.from_ps(p=self.p_out, s=inlet.state.s)
        dhs = ideal.h - inlet.state.h
        dh = dhs * self.efficiency

        state = fluid.from_ph(p=self.p_out, h=dh + inlet.state.h)
        stream = FlowStream(fluid=fluid, m_dot=inlet.m_dot, state=state)

        return ComponentOutput(W_dot=dh * inlet.m_dot, Q_dot=0.0, stream=stream)


class Condenser(Component):
    def run(self, inlet: FlowStream) -> ComponentOutput:
        fluid = inlet.fluid
        state = fluid.from_px(p=inlet.state.p, x=0.0)
        stream = FlowStream(fluid=fluid, m_dot=inlet.m_dot, state=state)
        dh = state.h - inlet.state.h

        return ComponentOutput(W_dot=0.0, Q_dot=dh * inlet.m_dot, stream=stream)


@dataclass
class CycleRunResult:
    streams: list[FlowStream]
    eta_th: float


def chain_components(
    state0: FlowStream, components: list[Component]
) -> tuple[list[ComponentOutput], float]:
    outputs = [ComponentOutput(W_dot=0.0, Q_dot=0.0, stream=state0)]

    for i, comp in enumerate(components, 1):
        outputs.append(comp.run(outputs[i - 1].stream))

    # Check if cycle is closed
    total_energy = 0.0
    total_work_output = 0.0
    total_heat_added = 0.0

    for out in outputs:
        total_energy += out.W_dot + out.Q_dot
        if out.W_dot < 0:
            total_work_output += abs(out.W_dot)
        if out.Q_dot > 0:
            total_heat_added += out.Q_dot

    eta_th = total_work_output / total_heat_added

    if abs(total_energy) <= 1e-3:
        print("Total energy = 0J, cycle is closed.")

    return outputs, eta_th


# %%

fluid = FluidProperties("water")
m_dot = 1.0
initial_state = fluid.from_px(1e3, x=0.0)
initial_stream = FlowStream(fluid=fluid, m_dot=m_dot, state=initial_state)
pump = Pump(efficiency=1.0, p_out=1e6)
boiler = Boiler(T_out=600)
# Turbine p_out must be equal to start pressure for the cycle to close.
turbine = Turbine(efficiency=1.0, p_out=5e5)
reheater = Boiler(T_out=600)
turbine2 = Turbine(efficiency=1.0, p_out=initial_state.p)
condenser = Condenser()

outputs1, eta1 = chain_components(
    initial_stream,
    components=[
        pump,
        boiler,
        turbine,
        reheater,
        turbine2,
        condenser,
    ],
)

print(f"Efficiency = {eta1 * 100:.2f}%")


# out2 = pump.run(initial_stream, fluid)
# out3 = boiler.run(out2.stream, fluid)
# out4 = turbine.run(out3.stream, fluid)
# out5 = reheater.run(out4.stream, fluid)
# out6 = turbine2.run(out5.stream, fluid)
# out1 = condenser.run(out6.stream, fluid)

# outputs = [out1, out2, out3, out4, out5, out6]

# %%
out2 = outputs1[1]
out3 = outputs1[2]
out4 = outputs1[3]
out5 = outputs1[4]
out6 = outputs1[5]
out1 = outputs1[6]

s12 = np.linspace(initial_state.s, out2.stream.state.s)
T12 = np.linspace(initial_state.T, out2.stream.state.T)

s23 = np.linspace(out2.stream.state.s, out3.stream.state.s, 500)
T23 = fluid.from_ps(out2.stream.state.p, s23).T

s34 = np.linspace(out3.stream.state.s, out4.stream.state.s)
T34 = np.linspace(out3.stream.state.T, out4.stream.state.T)

s45 = np.linspace(out4.stream.state.s, out5.stream.state.s, 500)
T45 = fluid.from_ps(out4.stream.state.p, s45).T

s56 = np.linspace(out5.stream.state.s, out6.stream.state.s)
T56 = np.linspace(out5.stream.state.T, out6.stream.state.T)

s61 = np.linspace(out6.stream.state.s, out1.stream.state.s, 500)
T61 = fluid.from_ps(out1.stream.state.p, s61).T

print(f"Efficiency = {eta1 * 100:.2f}%")


import matplotlib.pyplot as plt

s = np.concat([s12, s23, s34, s45, s56, s61])
T = np.concat([T12, T23, T34, T45, T56, T61])


def plot_sat_curve(fluid: str):
    T_triple = PropsSI("Ttriple", fluid)
    T_crit = PropsSI("Tcrit", fluid)
    s_crit = PropsSI("S", "T", T_crit, "Q", 0, fluid)

    T = np.linspace(T_triple, T_crit - 0.01, 500)

    s_l = PropsSI("S", "T", T, "Q", 0, fluid)
    s_v = PropsSI("S", "T", T, "Q", 1, fluid)

    plt.plot(s_l, T, linewidth=2.0)
    plt.plot(s_v, T, linewidth=2.0)
    plt.plot(s_crit, T_crit, "ko", label="c.p.")


plot_sat_curve(fluid.fluid)
plt.plot(np.round(s, 3), np.round(T, 3))
# plt.plot(initial_state.s, initial_state.T, "ko", label="1")
# plt.plot(out2.stream.state.s, out2.stream.state.T, "ko", label="2")
# plt.plot(
#     fluid.from_px(out2.stream.state.p, x=0).s,
#     fluid.from_px(out2.stream.state.p, x=0).T,
#     "ko",
#     label="2'",
# )
# plt.plot(
#     fluid.from_px(out2.stream.state.p, x=1).s,
#     fluid.from_px(out2.stream.state.p, x=1).T,
#     "ko",
#     label="3'",
# )
# plt.plot(out3.stream.state.s, out3.stream.state.T, "ko", label="3")
# plt.plot(out4.stream.state.s, out4.stream.state.T, "ko", label="4")
plt.ylabel("T [K]")
plt.xlabel("s [J/kg]")
plt.grid(True)


def main() -> None:
    plt.show()


# %%
