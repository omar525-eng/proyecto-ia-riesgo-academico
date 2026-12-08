# Fuente, licencia y permisos de los datos

## Conjunto de datos
- **Nombre:** Student Performance (archivo `student-por.csv`, materia de Lengua Portuguesa)
- **Autor / creador:** Paulo Cortez (Universidade do Minho, Portugal)
- **Repositorio oficial:** UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/320/student+performance
- **DOI:** https://doi.org/10.24432/C5TG7T
- **Fecha de donación al repositorio:** 26/11/2014
- **Artículo original:** P. Cortez y A. Silva (2008). *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of the 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), pp. 5-12, Porto, Portugal. ISBN 978-9077381-39-7.

## Licencia
**Creative Commons Attribution 4.0 International (CC BY 4.0).**
Permite copiar, redistribuir y adaptar los datos, incluso con fines académicos,
siempre que se dé el crédito al autor (cita de arriba). Por eso el CSV se incluye
en este repositorio, sin modificaciones.

## Cómo se obtuvo el archivo
El archivo se descargó de una copia pública de los archivos originales de UCI
incluida en el repositorio de ejemplos del libro *Regression and Other Stories*
(Gelman, Hill y Vehtari):

    https://raw.githubusercontent.com/avehtari/ROS-Examples/master/Student/data/student-por.csv

Se verificó que coincide con la descripción oficial: **649 filas, 33 columnas,
sin valores faltantes**, separado por `;`. También se incluye `student.txt`, la
descripción original de las variables escrita por el autor.

Huella SHA-256 del archivo usado (para comprobar que no cambió):

    a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f  student-por.csv

> Si quieres comprobarlo contra la fuente oficial, descarga el ZIP desde la
> página de UCI y compara el archivo `student-por.csv`.

## Datos personales
- Los datos son **reales**, recolectados en 2005-2006 en dos escuelas públicas de
  Portugal mediante reportes escolares y cuestionarios.
- **No contienen nombres, matrículas, direcciones ni ningún identificador
  personal.** Están anonimizados desde su publicación.
- Aun así, incluyen variables sensibles (sexo, consumo de alcohol, salud, vida
  sentimental). Este proyecto **no las usa** como entrada del modelo
  (minimización de datos; ver `src/config.py` y el informe técnico).
- No se agregó ningún dato sintético. Los casos de `ejemplos/` son alumnos reales
  del conjunto de prueba, excepto los casos límite 06-08, que son copias de un
  alumno real con valores modificados a propósito y están marcados como tales.
