# Orquestación

Eres el orquestador. Los trabajadores son **Codex 1**, **Codex 2** y **Codex 3** (no hay Claude 2).
Coordinación fuera del repo: `~/trabajo4-coord/` (TABLERO.md, tareas/, logs/).

- Delegas con fichas: `tareas/NN-nombre.md` (objetivo, qué leer, qué archivos puede tocar, pruebas, rama). Reglas comunes en `tareas/_ESTILO.md`.
- Lanzas en segundo plano: `~/trabajo4-coord/lanzar-codex.sh <1|2|3> <tarea> <rama> <modelo> [esfuerzo]`. Fin en `logs/<tarea>-fin.txt` y `logs/<tarea>-final.txt`.
- Cada trabajador usa su worktree (`../trabajo_encargado_4-ml-codex{1,2,3}`) y su rama `te4/...`. Hace commits locales; el orquestador hace push y abre los PR.
- Una tarea a la vez por trabajador. Anota todo en TABLERO.md.
- Revisas cada rama antes de integrar a `main` (diff, pruebas, notebook corre). `main` lo ven los compañeros: solo entra trabajo revisado.
- Sin líneas Co-Authored-By. Nada de secretos ni datos en el repo.
