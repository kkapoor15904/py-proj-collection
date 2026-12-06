# Submissions

Monorepo of independent simulation and coursework projects. Each directory under
`src/submissions/<project>/` is its own program (not one combined application).

They are installed together as the `submissions` package (`src` layout, `uv_build`) and
started from the repo root with `uv run` or `python -m`.

## Setup

- **Python** ≥ 3.14 (see `.python-version`)
- **[uv](https://docs.astral.sh/uv/)** for the environment and installs
- Runtime dependencies in `pyproject.toml`: NumPy, SciPy, SymPy, Matplotlib, Numba, VisPy, and PyQt6 (VisPy window backend for the orbit player and n-pendulum)

From the repo root:

```bash
uv sync
```

That creates `.venv` and installs this repo in editable mode, including the console
scripts below. Thermo (CoolProp) is optional:

```bash
uv sync --extra thermo
```

## Running

Always from the **repo root** (so `submissions` is on the path via the editable install).
You do not need to `cd` into a project directory or `source` the venv if you use `uv run`.

| Command | Module |
| --- | --- |
| `uv run orbit-player` | `python -m submissions.orbit_player` |
| `uv run npend` | `python -m submissions.npend` |
| `uv run simple-gyro` | `python -m submissions.simple_gyro` |
| `uv run ball-balance` | `python -m submissions.ball_balance` |
| `uv run pdes` | `python -m submissions.pdes` |
| `uv run adcs-orbit` | `python -m submissions.adcs_orbit_revamped` |
| `uv run thermo-rankine` | `python -m submissions.thermo` |

`thermo-rankine` needs `uv sync --extra thermo` first.

After `uv sync`, the same names exist as executables in `.venv/bin/` if the venv is
activated (`source .venv/bin/activate`).

## Projects

| Project | Path | Description |
| --- | --- | --- |
| Orbit player | `src/submissions/orbit_player/` | 3D Keplerian orbits (VisPy); Hill-frame Δv; hot-reload |
| N-pendulum | `src/submissions/npend/` | N-link pendulum EOM (SymPy) + animation |
| Simple gyro | `src/submissions/simple_gyro/` | Rigid-body / gyro dynamics (Numba + Matplotlib) |
| Ball balance | `src/submissions/ball_balance/` | Ball-on-bar dynamics + motor model (see project `README.md`) |
| PDEs | `src/submissions/pdes/` | RK4 experiments |
| ADCS / orbit | `src/submissions/adcs_orbit_revamped/` | Orbit / ADCS sketch |
| Thermo | `src/submissions/thermo/` | Rankine cycle and related utilities (CoolProp extra) |
| Spring | `src/submissions/spring/` | Placeholder / notebook (no console script) |

### Orbit player

```bash
uv run orbit-player
```

- Edit **`params.py`**: define `orbits` (`Orbit` dataclass), optional chaining via
  `apply_delta_v(r_P, dv_H)` (Δv in the **pre-impulse Hill frame**).
- The viewer reloads when **`params.py`** or **`gui.py`** changes (≈0.25 s poll).
- Adding or removing entries in `orbits` rebuilds the scene automatically.

## Layout

```
pyproject.toml          # package, scripts, optional thermo extra
src/submissions/
  orbit_player/
  npend/
  simple_gyro/
  ball_balance/
  pdes/
  thermo/
  spring/
  adcs_orbit_revamped/
```

Imports inside a project use the package path, for example
`from submissions.orbit_player import params`.
