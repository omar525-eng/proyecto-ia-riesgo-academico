"""Pruebas automáticas del prototipo (casos representativos y casos límite).

Ejecutar desde la raíz del proyecto:   python -m pytest -v
Requiere haber entrenado antes:        python src/experimentos.py
"""
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import config as C  # noqa: E402
from datos import cargar_datos, columnas_entrada  # noqa: E402
from predecir import ErrorEntrada, cargar_paquete, predecir  # noqa: E402

PAQUETE = cargar_paquete()


def ejemplo(nombre):
    d = json.loads((RAIZ / "ejemplos" / nombre).read_text(encoding="utf-8"))
    d.pop("_nota", None)
    return d


# ---------------------------------------------------------------- datos
def test_datos_tamano_y_clases():
    df = cargar_datos()
    assert df.shape[0] == 649
    assert int(df["riesgo"].sum()) == 100          # 15.4 % en riesgo
    assert df.isna().sum().sum() == 0


def test_sin_fuga_de_informacion():
    """Las calificaciones G2/G3 nunca entran; las variables sensibles tampoco."""
    for esc in C.ESCENARIOS:
        cols = columnas_entrada(esc)
        assert "G3" not in cols and "G2" not in cols
        assert not set(C.SENSIBLES) & set(cols)
    assert "G1" not in columnas_entrada("E1_alerta_temprana")
    assert "G1" in columnas_entrada("E2_con_primer_parcial")


# ---------------------------------------------------------------- casos representativos
def test_caso_1_bajo_riesgo():
    r = predecir(ejemplo("01_alumno_bajo_riesgo.json"), PAQUETE)
    assert r["escenario"] == "E1_alerta_temprana"
    assert not r["en_riesgo"]
    assert r["probabilidad_reprobar"] < r["umbral"]


def test_caso_2_alto_riesgo():
    r = predecir(ejemplo("02_alumno_alto_riesgo.json"), PAQUETE)
    assert r["en_riesgo"] and r["prioridad"] == "ALTA"
    assert r["factores_principales"][0]["variable"] == "failures"


def test_caso_3_parcial_cambia_escenario_y_detecta():
    """El alumno que E1 no detectó sí se detecta cuando ya hay primer parcial."""
    r1 = predecir(ejemplo("03_error_falso_negativo.json"), PAQUETE)
    r2 = predecir(ejemplo("04_mismo_alumno_con_parcial.json"), PAQUETE)
    assert not r1["en_riesgo"]
    assert r2["escenario"] == "E2_con_primer_parcial" and r2["en_riesgo"]


def test_mas_reprobadas_mas_riesgo():
    """Revisión de sentido común: subir materias reprobadas sube la probabilidad."""
    base = ejemplo("01_alumno_bajo_riesgo.json")
    probs = []
    for f in range(4):
        base["failures"] = f
        probs.append(predecir(base, PAQUETE)["probabilidad_reprobar"])
    assert probs == sorted(probs)


# ---------------------------------------------------------------- casos límite
def test_limite_valores_extremos_da_advertencia():
    r = predecir(ejemplo("06_limite_valores_extremos.json"), PAQUETE)
    assert 0.0 <= r["probabilidad_reprobar"] <= 1.0
    assert any("faltas" in a for a in r["advertencias"])


def test_rechaza_fuera_de_rango():
    with pytest.raises(ErrorEntrada, match="age"):
        predecir(ejemplo("07_invalido_fuera_de_rango.json"), PAQUETE)


def test_rechaza_incompleto():
    with pytest.raises(ErrorEntrada, match="Faltan datos"):
        predecir(ejemplo("08_incompleto.json"), PAQUETE)


def test_rechaza_categoria_invalida():
    a = ejemplo("01_alumno_bajo_riesgo.json")
    a["school"] = "UTA"
    with pytest.raises(ErrorEntrada, match="school"):
        predecir(a, PAQUETE)


def test_rechaza_texto_en_numero():
    a = ejemplo("01_alumno_bajo_riesgo.json")
    a["absences"] = "muchas"
    with pytest.raises(ErrorEntrada, match="absences"):
        predecir(a, PAQUETE)
