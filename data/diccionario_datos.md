# Diccionario de datos — `student-por.csv`

Fuente: UCI Machine Learning Repository, *Student Performance* (CC BY 4.0). Descripción original del autor en `raw/student.txt`. Traducción y columna «Uso» elaboradas para este proyecto.

- Registros: **649** alumnos (uno por fila). Columnas originales: **33**.
- Valores faltantes: **0**. Filas duplicadas: **0**.
- Alumnos en riesgo (G3 < 10): **100** (15.4%). Clases desbalanceadas.
- Alumnos con G3 = 0: **15**. Probablemente no presentaron el examen final (abandono); se conservan porque también son alumnos que necesitaban apoyo.
- Recolección: cuestionarios y reportes escolares, ciclo 2005-2006, dos escuelas de Portugal.

| # | Variable | Descripción | Tipo | Valores | Uso en este proyecto |
|---|---|---|---|---|---|
| 1 | `school` | Escuela del alumno | Categórica binaria | GP = Gabriel Pereira, MS = Mousinho da Silveira | E1 y E2 (también se usa para revisar sesgos) |
| 2 | `sex` | Sexo | Categórica binaria | F, M | Excluida por ética: atributo protegido (solo se usa para revisar sesgos) |
| 3 | `age` | Edad | Numérica entera | 15 a 22 | E1 y E2 |
| 4 | `address` | Tipo de zona donde vive | Categórica binaria | U = urbana, R = rural | E1 y E2 (también se usa para revisar sesgos) |
| 5 | `famsize` | Tamaño de la familia | Categórica binaria | LE3 = 3 o menos, GT3 = más de 3 | E1 y E2 |
| 6 | `Pstatus` | Situación de los padres | Categórica binaria | T = viven juntos, A = separados | E1 y E2 |
| 7 | `Medu` | Escolaridad de la madre | Ordinal | 0 ninguna, 1 primaria (4.º), 2 5.º-9.º grado, 3 secundaria, 4 superior | E1 y E2 |
| 8 | `Fedu` | Escolaridad del padre | Ordinal | igual que Medu | E1 y E2 |
| 9 | `Mjob` | Trabajo de la madre | Categórica | teacher, health, services, at_home, other | E1 y E2 |
| 10 | `Fjob` | Trabajo del padre | Categórica | teacher, health, services, at_home, other | E1 y E2 |
| 11 | `reason` | Motivo para elegir la escuela | Categórica | home, reputation, course, other | E1 y E2 |
| 12 | `guardian` | Tutor legal | Categórica | mother, father, other | E1 y E2 |
| 13 | `traveltime` | Tiempo de traslado casa-escuela | Ordinal | 1 <15 min, 2 15-30 min, 3 30 min-1 h, 4 >1 h | E1 y E2 |
| 14 | `studytime` | Horas de estudio por semana | Ordinal | 1 <2 h, 2 2-5 h, 3 5-10 h, 4 >10 h | E1 y E2 |
| 15 | `failures` | Materias reprobadas anteriormente | Numérica entera | 0-3 (4 = cuatro o más) | E1 y E2 |
| 16 | `schoolsup` | Apoyo educativo extra de la escuela | Binaria | yes, no | E1 y E2 |
| 17 | `famsup` | Apoyo educativo de la familia | Binaria | yes, no | E1 y E2 |
| 18 | `paid` | Clases particulares pagadas de la materia | Binaria | yes, no | E1 y E2 |
| 19 | `activities` | Actividades extracurriculares | Binaria | yes, no | E1 y E2 |
| 20 | `nursery` | Asistió a guardería | Binaria | yes, no | E1 y E2 |
| 21 | `higher` | Quiere estudiar educación superior | Binaria | yes, no | E1 y E2 |
| 22 | `internet` | Internet en casa | Binaria | yes, no | E1 y E2 |
| 23 | `romantic` | Tiene relación sentimental | Binaria | yes, no | Excluida por ética: dato sensible / privado |
| 24 | `famrel` | Calidad de las relaciones familiares | Ordinal | 1 muy mala a 5 excelente | E1 y E2 |
| 25 | `freetime` | Tiempo libre después de la escuela | Ordinal | 1 muy poco a 5 mucho | E1 y E2 |
| 26 | `goout` | Frecuencia de salidas con amigos | Ordinal | 1 muy baja a 5 muy alta | E1 y E2 |
| 27 | `Dalc` | Consumo de alcohol entre semana | Ordinal | 1 muy bajo a 5 muy alto | Excluida por ética: dato sensible / privado |
| 28 | `Walc` | Consumo de alcohol en fin de semana | Ordinal | 1 muy bajo a 5 muy alto | Excluida por ética: dato sensible / privado |
| 29 | `health` | Estado de salud actual | Ordinal | 1 muy malo a 5 muy bueno | Excluida por ética: dato sensible / privado |
| 30 | `absences` | Número de faltas escolares | Numérica entera | 0 a 93 según la documentación (en este archivo: 0 a 32) | E1 y E2 |
| 31 | `G1` | Calificación del 1.er periodo | Numérica entera | 0 a 20 | Solo en E2 (después del 1.er parcial) |
| 32 | `G2` | Calificación del 2.º periodo | Numérica entera | 0 a 20 | Excluida: casi igual a G3 (r = 0.92) y llega tarde |
| 33 | `G3` | Calificación final | Numérica entera | 0 a 20 (se aprueba con 10) | Excluida: es la respuesta (fuga de información) |
| 34 | `riesgo` | **Variable objetivo creada en este proyecto** | Binaria | 1 si G3 < 10 (reprueba), 0 si G3 ≥ 10 | Lo que se predice |

**Total de variables de entrada:** 25 en el escenario E1 (alerta temprana) y 26 en el escenario E2 (con el 1.er parcial).

**Preprocesamiento** (dentro de un `Pipeline`, ajustado solo con datos de entrenamiento): variables categóricas → *one-hot encoding*; variables numéricas y ordinales → estandarización (media 0, desviación 1). No hubo que imputar valores porque no hay faltantes.
