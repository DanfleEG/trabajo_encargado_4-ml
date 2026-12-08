"""Datos, particiones y métricas compartidos del Caso 1 (cancelaciones de hotel).

Uso típico:
    df = preparar(cargar())
    tr, te = particion_temporal(df)
    modelo = Pipeline([("prep", preprocesador()), ("m", RandomForestClassifier())])
    modelo.fit(tr[VARIABLES], tr[OBJETIVO])
    metricas(te[OBJETIVO], modelo.predict_proba(te[VARIABLES])[:, 1])
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

RAIZ = Path(__file__).resolve().parent
CSV = RAIZ / "datos" / "hotels.csv"
URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"
SEMILLA = 42
OBJETIVO = "is_canceled"

# Se conocen solo después de la reserva (delatan la respuesta o se actualizan hasta el check-in).
POSTERIORES = [
    "reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes",
    "required_car_parking_spaces",  # Se registra al llegar: 0 cancelaciones entre 7 409 tras la limpieza.
]

CATEGORICAS = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "agent",
]
NUMERICAS = [
    "lead_time", "arrival_date_month", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "days_in_waiting_list", "adr", "total_of_special_requests", "tiene_empresa",
]
VARIABLES = CATEGORICAS + NUMERICAS  # arrival_date_year queda fuera: solo sirve para partir en el tiempo

MESES = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def cargar():
    """Lee el CSV local (datos/hotels.csv); si no existe, lo baja de TidyTuesday y lo guarda."""
    if CSV.exists():
        return pd.read_csv(CSV)
    df = pd.read_csv(URL)
    CSV.parent.mkdir(exist_ok=True)
    df.to_csv(CSV, index=False)
    return df


def preparar(df):
    """Aplica las decisiones de limpieza de la P1 y devuelve una copia lista para modelar.

    - Quita reservas sin huéspedes (0 adultos, 0 niños y 0 bebés).
    - Quita adr negativo y adr > 1000 (un solo extremo de 5 400 € sin verificar).
    - Conserva las filas repetidas: sin id de reserva pueden ser reservas reales de un grupo,
      y la P5 necesita el número real de reservas por fecha.
    - agent vacío -> "sin_agente"; company se reduce a tiene_empresa (94 % vacío).
    - children vacío -> 0; country vacío -> "desconocido"; mes en texto -> número.
    """
    d = df.copy()
    d["children"] = d["children"].fillna(0)
    huespedes = d["adults"] + d["children"] + d["babies"]
    d = d[(huespedes > 0) & (d["adr"] >= 0) & (d["adr"] <= 1000)].copy()
    d["agent"] = d["agent"].map(lambda a: "sin_agente" if pd.isna(a) else str(int(a)))
    d["tiene_empresa"] = d["company"].notna().astype(int)
    d["country"] = d["country"].fillna("desconocido")
    d["arrival_date_month"] = d["arrival_date_month"].map(MESES)
    d["fecha_llegada"] = pd.to_datetime(dict(
        year=d["arrival_date_year"], month=d["arrival_date_month"], day=d["arrival_date_day_of_month"]))
    return d.drop(columns=POSTERIORES + ["company"]).reset_index(drop=True)


def particion_temporal(df):
    """Entrena con llegadas 2015-2016 y prueba con 2017."""
    es_2017 = df["arrival_date_year"] == 2017
    return df[~es_2017], df[es_2017]


def particion_aleatoria(df, semilla=SEMILLA):
    """Partición aleatoria estratificada del mismo tamaño que la temporal, para comparar."""
    tam = (df["arrival_date_year"] == 2017).mean()
    return train_test_split(df, test_size=tam, stratify=df[OBJETIVO], random_state=semilla)


def preprocesador(variables=VARIABLES):
    """Codifica categóricas como enteros (sirve para árboles); categorías nuevas -> -1."""
    cats = [c for c in CATEGORICAS if c in variables]
    nums = [c for c in variables if c not in cats]
    return ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
         ("num", "passthrough", nums)],
        verbose_feature_names_out=False,
    )


def metricas(y, prob, umbral=0.5):
    """Métricas de la clase 'cancela' (1) a partir de probabilidades."""
    pred = (np.asarray(prob) >= umbral).astype(int)
    return {
        "AUC": roc_auc_score(y, prob),
        "AP": average_precision_score(y, prob),
        "recall": recall_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "exactitud": accuracy_score(y, pred),
    }
