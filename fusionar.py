"""Genera el notebook del caso a partir de las partes disponibles."""

import ast
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from textwrap import dedent, fill

import nbformat

RAIZ = Path(__file__).resolve().parent
PARTES = (
    ("P1_auditoria.ipynb", "Auditoría de los datos antes de modelar"),
    ("P2_bagging.ipynb", "Del árbol al Bagging"),
    ("P3_random_forest.ipynb", "Random Forest e importancia de variables"),
    ("P4_boosting.ipynb", "AdaBoost, Gradient Boosting y validación en el tiempo"),
    ("P5_overbooking.ipynb", "Política de overbooking por hotel"),
)


def markdown(texto):
    return nbformat.v4.new_markdown_cell(dedent(texto).strip())


def codigo(texto):
    return nbformat.v4.new_code_cell(dedent(texto).strip())


def extraer_codigo(fuente, imports):
    lineas = fuente.splitlines()
    for nodo in ast.parse(fuente).body:
        quitar = False
        if isinstance(nodo, (ast.Import, ast.ImportFrom)):
            modulo = nodo.module if isinstance(nodo, ast.ImportFrom) else ""
            if modulo != "comun":
                imports[modulo].update(ast.unparse(alias) for alias in nodo.names)
            quitar = True
        elif isinstance(nodo, ast.Assign):
            quitar = any(
                isinstance(destino, ast.Name) and destino.id in {"raiz", "raiz_p4", "NUCLEOS_P4"}
                for destino in nodo.targets
            )
        elif isinstance(nodo, (ast.If, ast.Expr)):
            quitar = any(
                isinstance(llamada, ast.Call)
                and ast.unparse(llamada.func) in {"sys.path.insert", "ruta_prob_p4.parent.mkdir"}
                for llamada in ast.walk(nodo)
            )
            if isinstance(nodo, ast.If):
                quitar |= any(
                    isinstance(nombre, ast.Name) and nombre.id in {"raiz", "raiz_p4"}
                    for nombre in ast.walk(nodo.test)
                )
        if quitar:
            lineas[nodo.lineno - 1:nodo.end_lineno] = [""] * (nodo.end_lineno - nodo.lineno + 1)

    fuente = "\n".join(lineas)
    for carpeta in ("raiz", "raiz_p4", "RAIZ"):
        fuente = fuente.replace(f'{carpeta} / "cache"', "CARPETA_CACHE")
    fuente = (
        fuente.replace("NUCLEOS_P4", "N_JOBS")
        .replace("n_jobs=6", "n_jobs=N_JOBS")
        .replace('"n_jobs": 6', '"n_jobs": N_JOBS')
    )
    return re.sub(r"\n{4,}", "\n\n\n", fuente).strip()


def configuracion(imports):
    imports[""].discard("sys")
    imports["time"].discard("perf_counter")
    imports["warnings"].add("filterwarnings")
    imports["lightgbm.basic"].add("LGBMDeprecationWarning")
    lineas = [f"import {alias}" for alias in sorted(imports.pop(""))]
    for modulo, aliases in sorted(imports.items()):
        if not aliases:
            continue
        nombres = ", ".join(sorted(aliases))
        linea = f"from {modulo} import {nombres}"
        if len(linea) > 100:
            nombres = fill(nombres + ",", width=96, initial_indent="    ", subsequent_indent="    ")
            linea = f"from {modulo} import (\n{nombres}\n)"
        lineas.append(linea)

    bloques = [
        'import os\nfrom time import perf_counter\n\n'
        'os.environ["PYTHONWARNINGS"] = "ignore"\n'
        'inicio_ejecucion = perf_counter()',
        "\n".join(lineas),
        'N_JOBS = 6\n'
        'filterwarnings("ignore", category=LGBMDeprecationWarning)\n'
        'filterwarnings(\n'
        '    "ignore", message=r"`sklearn[.]utils[.]parallel[.]delayed` should be used with",\n'
        '    category=UserWarning, module=r"sklearn[.]utils[.]parallel",\n'
        ')',
    ]
    return codigo("\n\n".join(bloques))


def cierre(hay_p5):
    celdas = [markdown("""
        <a id="respuestas"></a>

        # Respuestas y recomendación

        ### Pregunta 1. Auditoría
        Se canceló el 37,04 % de las reservas originales. Excluimos los campos conocidos después de reservar y conservamos las filas repetidas porque pueden representar reservas reales de un grupo. La concentración de `Non Refund` en grupos y agencias ayuda a interpretar su tasa de cancelación del 99,36 %.

        ### Pregunta 2. Árbol y Bagging
        Limitar la profundidad a 8 redujo la brecha entre ajuste y validación. Bagging con 300 árboles obtuvo un AUC de 0,9575 en CV y de 0,9592 OOB. El promedio reduce la influencia de los errores de cada árbol.

        ### Pregunta 3. Random Forest
        Con `sqrt`, el bosque obtuvo un AUC de 0,9595 en CV y redujo la correlación de errores entre árboles. Para explicar el modelo mostramos la permutación en reservas separadas, donde `country` y `agent` aportaron más información predictiva.

        ### Pregunta 4. Validación temporal
        La tabla reúne los cinco modelos del enunciado y LightGBM como comparación adicional. Medimos todas las filas sobre llegadas de 2017, después de elegir los parámetros con datos anteriores a ese año en la partición temporal.
    """), codigo("""
        tabla_final = tabla_metricas_p4.loc[
            tabla_metricas_p4["Partición"].eq("Temporal")
        ].drop(columns="Partición").set_index("Puesto")
        display(tabla_final.style.format(precision=4, decimal=","))

        display(Markdown(
            f"En 2017, {nombre_p4} obtuvo el mayor AUC "
            f"({numero_p4(lider_p4['AUC'], 4)}). En la partición aleatoria lideró "
            f"{res_aleatoria.iloc[0]['Modelo']}. Para estimar el desempeño en reservas futuras "
            "tomamos la prueba temporal como referencia."
        ))
    """)]
    if hay_p5:
        celdas.extend([
            markdown("""
                <a id="resumen-p5"></a>

                ### Pregunta 5. Política por hotel
                Proponemos cupos diarios diferenciados y calculados sin el país del huésped. En City empezaríamos simulando sin vender habitaciones extra. En Resort revisaríamos la calibración con datos recientes antes de autorizar cupos, sobre todo en fechas con pocas alternativas de reubicación.
            """),
            codigo("""
                display(resumen_politica_p5.loc[[
                    "Umbral", "Margen en habitaciones", "Extras por noche", "Ahorro simulado 2017",
                ]])
            """),
        ])
    else:
        celdas.append(markdown("""
            <a id="resumen-p5"></a>

            ### Pregunta 5. Política por hotel
            La evaluación de umbrales, cupos diarios y costos por hotel se incorporará con la Pregunta 5. Para esa decisión usamos las probabilidades de cancelación y el costo de una habitación vacía frente al costo de reubicar a un huésped.
        """))
    celdas.append(codigo("""
        minutos, segundos = divmod(round(perf_counter() - inicio_ejecucion), 60)
        print(f"Tiempo de ejecución: {minutos} min {segundos:02d} s")
    """))
    return celdas


def fusionar(raiz=RAIZ):
    imports = defaultdict(set)
    comunes = extraer_codigo((raiz / "comun.py").read_text(encoding="utf-8"), imports)
    comunes = comunes.replace("Path(__file__).resolve().parent", "Path.cwd()")
    comunes += '\n\n\nnp.random.seed(SEMILLA)\nCARPETA_CACHE = RAIZ / "cache"\nCARPETA_CACHE.mkdir(exist_ok=True)'
    celdas = [markdown('<a id="funciones-comunes"></a>\n\n## 0. Funciones comunes'), codigo(comunes)]
    indice = ["- [0. Funciones comunes](#funciones-comunes)"]
    hay_p5 = (raiz / "partes" / PARTES[-1][0]).is_file()
    for numero, (archivo, titulo) in enumerate(PARTES, 1):
        ruta = raiz / "partes" / archivo
        if numero == 5 and not hay_p5:
            indice.append("- [Pregunta 5. Política de overbooking por hotel (pendiente)](#resumen-p5)")
            break

        indice.append(f"- [Pregunta {numero}. {titulo}](#pregunta-{numero})")
        seccion = 0
        for celda in nbformat.read(ruta, as_version=4).cells:
            fuente = celda.source.strip()
            if celda.cell_type == "code":
                fuente = extraer_codigo(fuente, imports).replace("preparar(cargar())", "p1")
                fuente = fuente.replace(
                    'display(crudo[["hotel", "arrival_date_year", "lead_time", "deposit_type", OBJETIVO]].head(3))\n',
                    "",
                )
                if fuente:
                    celdas.append(codigo(fuente))
            elif celda.cell_type == "markdown" and fuente:
                fuente = fuente.replace("de `comun.py`", "definidas en [Funciones comunes](#funciones-comunes)")
                fuente = re.sub(
                    r"El ajuste tarda [\d,]+ s frente a [\d,]+ s con todas las variables\.",
                    "El ajuste con `sqrt` evalúa menos cortes por nodo y tarda menos.",
                    fuente,
                )
                if fuente.startswith("# "):
                    _, salto, resto = fuente.partition("\n")
                    fuente = f'<a id="pregunta-{numero}"></a>\n\n# Pregunta {numero}. {titulo}{salto}{resto}'
                elif fuente.startswith("## "):
                    seccion += 1
                    encabezado, salto, resto = fuente.partition("\n")
                    subtitulo = re.sub(r"^\d+(?:\.[a-z0-9]+)?(?:\.\s+|\s+·\s+)", "", encabezado[3:])
                    fuente = f"## {numero}.{seccion}. {subtitulo}{salto}{resto}"
                celdas.append(markdown(fuente))

    portada = markdown(f"""
        # Caso 1. Cancelaciones de hotel y modelos de ensamble

        **Máquinas de Aprendizaje · Profesora Mag. Solange Basualdo Najera**

        **Integrantes**

        - Danilo Estrella Guerra
        - Jose Enmanuel Vargas Cespedes
        - Bruno Candiotti Neyra

        **Fecha** {date.today():%d/%m/%Y}

        Abre este notebook en Jupyter o Colab y ejecuta todas las celdas. El notebook incluye las funciones comunes y descarga el archivo desde TidyTuesday si falta `datos/hotels.csv`.

        En Colab, prepara la sesión con las versiones usadas en el caso. Ejecuta `%pip install scikit-learn==1.9.1 lightgbm==4.7.0` en una celda temporal y reinicia la sesión antes de ejecutar el análisis.

        ## Índice
    """)
    portada.source += "\n\n" + "\n".join([*indice, "- [Respuestas y recomendación](#respuestas)"])
    cuaderno = nbformat.v4.new_notebook(
        cells=[portada, configuracion(imports), *celdas, *cierre(hay_p5)],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    nbformat.write(cuaderno, raiz / "TE4_Caso1.ipynb")


if __name__ == "__main__":
    fusionar()
