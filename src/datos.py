"""Carga de datos, variable objetivo y preprocesamiento."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C


def cargar_datos(ruta=C.DATOS_CSV) -> pd.DataFrame:
    """Lee el CSV original (separado por ';') y crea la etiqueta 'riesgo'."""
    df = pd.read_csv(ruta, sep=";")
    # En el archivo original G1 y G2 vienen entre comillas; los pasamos a número.
    for col in ["G1", "G2", "G3"]:
        df[col] = pd.to_numeric(df[col])
    df["riesgo"] = (df["G3"] < C.UMBRAL_APROBATORIO).astype(int)
    return df


def columnas_entrada(escenario: str, minimizado: bool = True) -> list[str]:
    """Regresa la lista de variables de entrada según el escenario.

    minimizado=True quita las variables sensibles (decisión ética del proyecto).
    """
    usa_g1 = C.ESCENARIOS[escenario]["usa_G1"]
    cols = C.CATEGORICAS + C.NUMERICAS
    excluir = set(C.SIEMPRE_EXCLUIDAS)
    if not usa_g1:
        excluir.add("G1")
    if minimizado:
        excluir |= set(C.SENSIBLES)
    return [c for c in cols if c not in excluir]


def crear_preprocesador(columnas: list[str]) -> ColumnTransformer:
    """One-hot para categóricas y estandarización para numéricas.

    Va dentro de un Pipeline, así que solo "aprende" medias y categorías con los
    datos de entrenamiento (evita fuga de información hacia la prueba).
    """
    cat = [c for c in columnas if c in C.CATEGORICAS]
    num = [c for c in columnas if c in C.NUMERICAS]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat),
        ("num", StandardScaler(), num),
    ])
