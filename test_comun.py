from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from comun import (OBJETIVO, POSTERIORES, VARIABLES, cargar, metricas,
                   particion_aleatoria, particion_temporal, preparar, preprocesador)

D = preparar(cargar())


def test_limpieza():
    assert not set(POSTERIORES) & set(D.columns)
    assert (D["adr"] >= 0).all() and (D["adr"] <= 1000).all()
    assert ((D["adults"] + D["children"] + D["babies"]) > 0).all()
    assert D[VARIABLES].notna().all().all()


def test_particiones():
    tr, te = particion_temporal(D)
    assert set(te["arrival_date_year"]) == {2017} and 2017 not in set(tr["arrival_date_year"])
    tra, tea = particion_aleatoria(D)
    assert abs(len(tea) - len(te)) <= 1


def test_variables_disponibles_al_reservar():
    assert "required_car_parking_spaces" in POSTERIORES
    assert not set(POSTERIORES) & set(VARIABLES)
    assert {"deposit_type", "adr", "days_in_waiting_list", "total_of_special_requests"} <= set(VARIABLES)


def test_pipeline_corre():
    tr, te = particion_temporal(D)
    m = Pipeline([("prep", preprocesador()), ("m", DecisionTreeClassifier(max_depth=4))])
    m.fit(tr[VARIABLES], tr[OBJETIVO])
    r = metricas(te[OBJETIVO], m.predict_proba(te[VARIABLES])[:, 1])
    assert 0.6 < r["AUC"] < 1
