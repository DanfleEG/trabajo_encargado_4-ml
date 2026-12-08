# Orquestación

Eres el orquestador. Los trabajadores son **Codex 1**, **Codex 2** y **Codex 3** (no hay Claude 2).
Coordinación fuera del repo: `~/trabajo4-coord/` (TABLERO.md, tareas/, logs/).

- Delegas con fichas: `tareas/NN-nombre.md` (objetivo, qué leer, qué archivos puede tocar, pruebas, rama). Reglas comunes en `tareas/_ESTILO.md`.
- Los trabajadores son Codex interactivos en paneles de Herdr (agentes `codex1..3`, mitad derecha de la pantalla; la izquierda es del orquestador). Se les manda la ficha con `herdr agent prompt codexN "Lee la ficha ..."` y se espera con `herdr agent wait codexN`. Cada panel tiene su `CODEX_HOME` (~/.codex, ~/.codex-cuenta2, ~/.codex-cuenta3).
- Fuentes del curso: Obsidian `Universidad/Ciclo 26-II/A - Machine Learning/` (S13 ensambles, S14 boosting) y NotebookLM "S13/S14 - ML Solange".
- El orquestador no resuelve preguntas: prepara fichas, revisa e integra.
- Cada trabajador usa su worktree (`../trabajo_encargado_4-ml-codex{1,2,3}`) y su rama `te4/...`. Hace commits locales; el orquestador hace push y abre los PR.
- Una tarea a la vez por trabajador. Anota todo en TABLERO.md.
- Revisas cada rama antes de integrar a `main` (diff, pruebas, notebook corre). `main` lo ven los compañeros: solo entra trabajo revisado.
- Sin líneas Co-Authored-By. Nada de secretos ni datos en el repo.
