"""Configuración central del proyecto.

Aquí están las rutas, la semilla y las listas de variables, para que todos
los scripts usen exactamente lo mismo y los resultados se puedan repetir.
"""
from pathlib import Path

# ---------------------------------------------------------------- rutas
RAIZ = Path(__file__).resolve().parents[1]
DATOS_CSV = RAIZ / "data" / "raw" / "student-por.csv"
RESULTADOS = RAIZ / "results"
FIGURAS = RESULTADOS / "figuras"
MODELOS = RAIZ / "models"
MODELO_FINAL = MODELOS / "modelo_final.joblib"

# ---------------------------------------------------------------- reproducibilidad
SEMILLA = 42                 # misma semilla en división, validación y modelos
PROPORCION_PRUEBA = 0.25     # 75 % entrenamiento / 25 % prueba (como en clase)
FOLDS_CV = 5                 # validación cruzada estratificada dentro del entrenamiento
REPETICIONES_ESTABILIDAD = 20  # divisiones distintas para medir la variación

# ---------------------------------------------------------------- variable objetivo
# En Portugal las calificaciones van de 0 a 20 y se aprueba con 10.
# "En riesgo" = calificación final G3 menor que 10 (reprobaría la materia).
UMBRAL_APROBATORIO = 10

# Métrica principal: F2. Es como F1 pero le da el doble de peso al recall,
# porque NO detectar a un alumno en riesgo (falso negativo) cuesta más que
# una falsa alarma (una plática de tutoría que no hacía falta).
BETA = 2

# Objetivos medibles definidos ANTES de la evaluación final en prueba
OBJETIVOS = {
    "E1_alerta_temprana": {"recall_min": 0.60, "superar_regla_en": "f2"},
    "E2_con_primer_parcial": {"recall_min": 0.80, "superar_regla_en": "f2"},
}

# ---------------------------------------------------------------- variables
# Variables que NO se usan nunca como entrada:
#   G3  -> es lo que queremos predecir (sería hacer trampa)
#   G2  -> segunda calificación parcial; casi igual a G3 y llega demasiado tarde
#          para ayudar al alumno.
SIEMPRE_EXCLUIDAS = ["G2", "G3"]

# Variables que quitamos por ética (minimización de datos, ver informe):
#   sex       -> atributo protegido; no debe decidir el riesgo de una persona
#   romantic  -> vida privada, no aporta a una intervención escolar
#   Dalc/Walc -> consumo de alcohol: dato sensible
#   health    -> estado de salud: dato sensible
SENSIBLES = ["sex", "romantic", "Dalc", "Walc", "health"]

CATEGORICAS = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]
NUMERICAS = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1",
]

# Escenarios de uso
#   E1 "alerta temprana": al inicio del curso, sin ninguna calificación.
#   E2 "después del 1er parcial": ya se conoce G1.
ESCENARIOS = {
    "E1_alerta_temprana": {"usa_G1": False},
    "E2_con_primer_parcial": {"usa_G1": True},
}

# Rangos válidos (según la documentación oficial del dataset) para validar
# la entrada del prototipo.
RANGOS = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4),
    "studytime": (1, 4), "failures": (0, 4), "famrel": (1, 5),
    "freetime": (1, 5), "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5),
    "health": (1, 5), "absences": (0, 93), "G1": (0, 20),
}
VALORES = {
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["U", "R"],
    "famsize": ["LE3", "GT3"], "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    **{c: ["yes", "no"] for c in ["schoolsup", "famsup", "paid", "activities",
                                  "nursery", "higher", "internet", "romantic"]},
}

# Niveles de prioridad para el tutor (sobre la probabilidad del modelo)
#   ALTA  : probabilidad >= 0.50
#   MEDIA : umbral del modelo <= probabilidad < 0.50
#   sin alerta : probabilidad < umbral
PRIORIDAD_ALTA = 0.50
