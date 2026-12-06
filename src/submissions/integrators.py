def rk4_step(f, t, y, dt, *args):
    k1 = f(t, y, *args)
    k2 = f(t + dt / 2, y + k1 * dt / 2, *args)
    k3 = f(t + dt / 2, y + k2 * dt / 2, *args)
    k4 = f(t + dt, y + k3 * dt, *args)

    return y + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6
