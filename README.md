# Submissions

Monorepo of **independent** simulation projects. Each project is self-contained under
`src/submissions/<project>/` and is meant to be run on its own (not as one combined app).

## Projects

| Project | Path | Run |
| --- | --- | --- |
| N-pendulum | `src/submissions/npend/` | `python src/submissions/npend/main.py` |
| Simple gyro | `src/submissions/simple_gyro/` | `python src/submissions/simple_gyro/main.py` |

## Layout

```
src/submissions/
  npend/          # multi-link pendulum (SymPy EOM + VisPy animation)
  simple_gyro/    # rigid-body / gyro dynamics (Numba + Matplotlib)
```

Shared tooling (`pyproject.toml`, `.venv`) lives at the repo root; project code does not
depend on a common library API.
