# %%
from dataclasses import dataclass

import numpy as np
from submissions.thermo.utils import (
    Component,
    ComponentOutput,
    FlowStream,
    FluidProperties,
    ThermoState,
)


@dataclass
class LPCompressor(Component):
    pt_ratio: float
    eta_is: float

    def run(self, inlet: FlowStream) -> ComponentOutput:
        # calculate total outlet pressure
        pt_out = inlet.p_total * self.pt_ratio
        # calculate ideal total state using ds=0 and pt
        outlet_ideal_total = inlet.fluid.from_ps(p=pt_out, s=inlet.state.s)
        # compute isentropic change in total enthalpy
        dht_isentropic = outlet_ideal_total.h - inlet.h_total
        # compute real change in total enthalpy using isentropic efficiency
        dht = dht_isentropic / self.eta_is  # (>1)
        # compute real total state at outlet
        outlet_real_total = inlet.fluid.from_ph(p=pt_out, h=dht + inlet.h_total)

        outlet_real = inlet.fluid.from_ph()

        return ComponentOutput(
            W_dot=inlet.m_dot * dht,
            Q_dot=0.0,
            stream=FlowStream(
                fluid=inlet.fluid, m_dot=inlet.m_dot, state=outlet_real_total
            ),
        )
