# Trabajo Encargado 4 · Caso 1: cancelaciones de hotel con ensambles

Árbol de decisión, Bagging, Random Forest, AdaBoost y Gradient Boosting sobre *Hotel Booking Demand* (119 390 reservas, dos hoteles de Portugal). Enunciado y rúbrica: [`docs/enunciado.md`](docs/enunciado.md).

## Cómo correrlo

```bash
python -m venv .venv && .venv/bin/pip install pandas scikit-learn matplotlib lightgbm jupyter
.venv/bin/python -m pytest -q          # comun.py: limpieza, particiones y métricas
.venv/bin/jupyter lab                  # los datos se bajan solos a datos/ la primera vez
```

## Estructura

- `comun.py`: carga, limpieza (P1), partición temporal 2015-16 / 2017 y métricas.
- `partes/`: un notebook por pregunta mientras se trabaja.
- `TE4_Caso1.ipynb`: notebook final (cuando se integren las partes).

`main` solo tiene trabajo revisado; lo que está en curso vive en ramas `te4/...`.
