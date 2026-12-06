# Submissions

Monorepo of **independent** simulation and coursework projects. Each directory under
`src/submissions/<project>/` is self-contained and is run on its own (not as one combined
application).

## Setup

- **Python** ≥ 3.14 (see `.python-version`)
- Dependencies are declared in `pyproject.toml` (NumPy, SciPy, SymPy, Matplotlib, Numba,
  VisPy, etc.)

From the repo root:

```bash
uv sync
# or: python -m venv .venv && pip install -e .
```

Activate the virtualenv, then run a project **from that project’s directory** so local
imports (`import gui`, `import params`, …) resolve:

```bash
cd src/submissions/<project>
python main.py
```

## Projects

| Project | Path | Description |
| --- | --- | --- |
| Orbit player | `src/submissions/orbit_player/` | 3D Keplerian orbits (VisPy); Hill-frame Δv; hot-reload |
| N-pendulum | `src/submissions/npend/` | N-link pendulum EOM (SymPy) + animation |
| Simple gyro | `src/submissions/simple_gyro/` | Rigid-body / gyro dynamics (Numba + Matplotlib) |
| Ball balance | `src/submissions/ball_balance/` | Ball-on-bar dynamics + motor model (see project `README.md`) |
| PDEs | `src/submissions/pdes/` | RK4 experiments (notebook-style scripts) |
| ADCS / orbit | `src/submissions/adcs_orbit_revamped/` | Orbit / ADCS sketch (script) |
| Thermo | `src/submissions/thermo/` | Rankine and related utilities |
| Spring | `src/submissions/spring/` | Placeholder / notebook |

### Orbit player

```bash
cd src/submissions/orbit_player
python main.py
```

- Edit **`params.py`**: define `orbits` (`Orbit` dataclass), optional chaining via
  `apply_delta_v(r_P, dv_H)` (Δv in the **pre-impulse Hill frame**).
- The viewer reloads when **`params.py`** or **`gui.py`** changes (≈0.25 s poll).
- Adding or removing entries in `orbits` rebuilds the scene automatically.

### N-pendulum

```bash
cd src/submissions/npend
python main.py
```

### Simple gyro

```bash
cd src/submissions/simple_gyro
python main.py
```

## Layout

```
src/submissions/
  orbit_player/   # params.py, gui.py, utils.py, main.py
  npend/            # SymPy EOM + VisPy
  simple_gyro/      # Numba RK4 + plots
  ball_balance/     # dynamics notes + simulation
  pdes/
  thermo/
  spring/
  adcs_orbit_revamped/
  integrators.py    # shared snippets (not a package API)
```

Shared tooling (`pyproject.toml`, `.venv`) lives at the repo root. Project code does not
depend on a common library layer beyond optional local copies of helpers.