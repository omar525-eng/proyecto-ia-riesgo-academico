# Alerta temprana de riesgo académico con aprendizaje supervisado

**Proyecto final — Fundamentos de Inteligencia Artificial**
Ingeniería en Tecnologías de la Información e Innovación Digital · Universidad Tecnológica de Aguascalientes
Autor: Omar Eduardo Ornelas Hernández · Diciembre 2026

## ¿Qué hace?
Un sistema que **recibe los datos de un alumno** (hábitos de estudio, historial,
contexto familiar), los **procesa con un modelo de aprendizaje supervisado** y
**predice la probabilidad de que repruebe** la materia, para que un tutor pueda
darle apoyo **antes** de que sea tarde.

Funciona en dos momentos del curso:

| Escenario | Cuándo | Modelo elegido | Resultado en prueba |
|---|---|---|---|
| **E1 · Alerta temprana** | Al inicio, sin calificaciones | Red neuronal MLP | Detecta 80 % de los alumnos en riesgo (la regla simple, 40 %) |
| **E2 · Con 1.er parcial** | Después del primer parcial | SVM lineal | Recall 84 %; **empata** con la regla "parcial 1 < 10" |

Datos reales: *Student Performance* (UCI, CC BY 4.0), 649 alumnos de dos escuelas
de Portugal. Ver `data/FUENTE_Y_LICENCIA.md` y `data/diccionario_datos.md`.

## Estructura
```
proyecto-ia-riesgo-academico/
├── README.md                  este archivo
├── requirements.txt           dependencias (versiones usadas)
├── data/
│   ├── raw/student-por.csv    datos originales sin modificar
│   ├── raw/student.txt        descripción original del autor
│   ├── diccionario_datos.md   variables, tipos, valores y uso
│   └── FUENTE_Y_LICENCIA.md   procedencia, licencia, permisos
├── src/
│   ├── config.py              semilla, rutas, variables, objetivos
│   ├── datos.py               carga, etiqueta "riesgo", preprocesamiento
│   ├── modelos.py             líneas base, KNN, SVM, MLP, ajuste de umbral
│   ├── graficas.py            gráficas
│   ├── experimentos.py        TODO el entrenamiento y la evaluación
│   └── predecir.py            PROTOTIPO (entrada -> proceso -> salida)
├── notebooks/proyecto_final.ipynb   recorrido completo con resultados
├── ejemplos/                  8 alumnos de prueba (JSON), incluye casos límite
├── tests/test_casos.py        11 pruebas automáticas (pytest)
├── models/modelo_final.joblib modelo entrenado (E1 y E2)
└── results/                   métricas (CSV/JSON), figuras, bitácoras
```

## Cómo ejecutarlo
Requisitos: Python 3.11 o superior (probado con 3.13; debe funcionar con 3.14).

```bash
# 1. (opcional) crear entorno virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / Mac

# 2. instalar dependencias
pip install -r requirements.txt

# 3. entrenar y evaluar todo (≈2 minutos). Regenera results/ y models/
python src/experimentos.py

# 4. usar el prototipo
python src/predecir.py --demo                                    # corre los 8 ejemplos
python src/predecir.py --json ejemplos/02_alumno_alto_riesgo.json  # un alumno
python src/predecir.py --interactivo                             # capturar por consola

# 5. pruebas automáticas
python -m pytest -v
```

> Si tu versión de scikit-learn es diferente y `models/modelo_final.joblib`
> marca un error al cargarse, solo vuelve a correr el paso 3.

### Ejemplo de salida
```
  Escenario : E1_alerta_temprana  (modelo: Red neuronal (MLP))
  Probabilidad estimada de reprobar: 84.6%   (umbral de alerta: 10%)
  RESULTADO : >>> EN RIESGO <<<  prioridad ALTA -> canalizar a tutoría para revisión
  Factores que más suben la probabilidad:
    - materias reprobadas antes: 3 (típico: 0) -> si fuera típico bajaría 61.1%
    - escuela: MS (típico: GP) -> si fuera típico bajaría 14.0%
    - quiere estudiar universidad: no (típico: yes) -> si fuera típico bajaría 7.3%
  Nota: es un apoyo para el tutor; la decisión final es humana.
```

## Metodología en breve
1. **Etiqueta:** `riesgo = 1` si la calificación final G3 < 10 (escala 0-20). 100 de 649 alumnos (15.4 %).
2. **Variables:** se excluyen G2 y G3 (fuga de información) y, por ética, sexo, alcohol, salud y vida sentimental.
3. **División:** 75 % entrenamiento / 25 % prueba, estratificada, semilla 42 (`results/particion.csv`).
4. **Ajuste:** `GridSearchCV` con validación cruzada estratificada de 5 pliegues **solo en entrenamiento**; luego se elige el umbral de probabilidad que maximiza F2, también solo con entrenamiento.
5. **Comparación:** dos líneas base (clase mayoritaria y una regla escrita a mano) contra KNN, SVM y red neuronal MLP.
6. **Evaluación:** una sola vez en prueba (163 alumnos no usados en el ajuste) + 20 divisiones distintas para medir la variación.
7. **Ética:** revisión de desempeño por sexo, escuela y zona; prueba de una mitigación.

Métrica principal: **F2** (da más peso al recall), porque dejar sin apoyo a un
alumno que va a reprobar cuesta más que una plática de tutoría de más.

## Reproducibilidad
- Semilla fija (`SEMILLA = 42`) en división, validación y modelos.
- `results/log_ejecucion.txt` guarda la salida completa de la última ejecución.
- `results/particion.csv` indica qué alumno quedó en entrenamiento y cuál en prueba.

## Licencia y créditos
- Código: uso académico.
- Datos: Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T — CC BY 4.0.
