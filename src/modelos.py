"""Definición de líneas base, modelos de IA y ajuste del umbral de decisión."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import fbeta_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import config as C
from datos import crear_preprocesador


class ReglaSimple(BaseEstimator, ClassifierMixin):
    """Línea base "sin IA": una regla escrita a mano, como haría un tutor.

    - Sin calificaciones (E1): en riesgo si ya reprobó alguna materia antes.
    - Con primer parcial (E2): en riesgo si sacó menos de 10 en el parcial 1.
    """

    def __init__(self, usa_g1=False):
        self.usa_g1 = usa_g1

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        if self.usa_g1:
            return (X["G1"] < C.UMBRAL_APROBATORIO).astype(int).to_numpy()
        return (X["failures"] >= 1).astype(int).to_numpy()

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


def lineas_base(usa_g1: bool) -> dict:
    return {
        "Base: clase mayoritaria": DummyClassifier(strategy="most_frequent"),
        "Base: regla simple": ReglaSimple(usa_g1=usa_g1),
    }


def modelos_y_rejillas(columnas: list[str]) -> dict:
    """Los tres modelos supervisados vistos en clase, cada uno con su rejilla
    de hiperparámetros. El preprocesador va dentro del Pipeline."""
    def pipe(modelo):
        return Pipeline([("prep", crear_preprocesador(columnas)), ("modelo", modelo)])

    return {
        "KNN": (
            pipe(KNeighborsClassifier()),
            {"modelo__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
             "modelo__weights": ["uniform", "distance"]},
        ),
        "SVM": (
            # La SVM da una "distancia a la frontera"; CalibratedClassifierCV la
            # convierte en probabilidad (método sigmoide de Platt).
            pipe(CalibratedClassifierCV(SVC(class_weight="balanced"),
                                        method="sigmoid", cv=3, ensemble=False)),
            [{"modelo__estimator__kernel": ["linear"],
              "modelo__estimator__C": [0.01, 0.1, 1]},
             {"modelo__estimator__kernel": ["rbf"],
              "modelo__estimator__C": [0.1, 1, 10],
              "modelo__estimator__gamma": ["scale", 0.01, 0.1]}],
        ),
        "Red neuronal (MLP)": (
            pipe(MLPClassifier(max_iter=2000, random_state=C.SEMILLA)),
            {"modelo__hidden_layer_sizes": [(8,), (16,), (32, 16)],
             "modelo__alpha": [0.001, 0.1, 1.0, 3.0]},
        ),
    }


def ajustar_umbral(modelo, X_ent, y_ent, semilla=C.SEMILLA):
    """Elige a partir de qué probabilidad se marca "en riesgo".

    Solo usa datos de ENTRENAMIENTO: hace validación cruzada, obtiene
    probabilidades de alumnos que el modelo no vio en cada vuelta y prueba
    umbrales de 0.05 a 0.90. Se queda con el que da mejor F2 (métrica que
    pesa más no dejar escapar a un alumno en riesgo).
    Hace falta porque solo ~15 % de los alumnos reprueba (clases desbalanceadas).
    Regresa (umbral, F2 de validación cruzada con ese umbral).
    """
    cv = StratifiedKFold(C.FOLDS_CV, shuffle=True, random_state=semilla)
    proba = cross_val_predict(modelo, X_ent, y_ent, cv=cv,
                              method="predict_proba")[:, 1]
    umbrales = np.round(np.arange(0.05, 0.91, 0.05), 2)
    f2s = [fbeta_score(y_ent, (proba >= u).astype(int), beta=C.BETA, zero_division=0)
           for u in umbrales]
    i = int(np.argmax(f2s))
    return float(umbrales[i]), float(f2s[i])
