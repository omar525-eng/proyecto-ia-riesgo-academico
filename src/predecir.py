"""Prototipo: sistema de alerta temprana de riesgo académico.

Flujo completo  ENTRADA -> PROCESAMIENTO -> SALIDA:
  entrada  : datos de un alumno (archivo JSON o preguntas en consola)
  proceso  : validación + modelo entrenado (red neuronal o SVM)
  salida   : probabilidad de reprobar, decisión (en riesgo / sin riesgo)
             y los factores que más empujan la predicción.

Uso (desde la raíz del proyecto):
    python src/predecir.py --json ejemplos/alumno_alto_riesgo.json
    python src/predecir.py --interactivo
    python src/predecir.py --demo          # corre todos los ejemplos

Si el JSON trae "G1" (calificación del primer parcial) se usa el modelo del
escenario E2; si no, el de alerta temprana E1.

IMPORTANTE: la salida es un APOYO para el tutor, no una decisión automática.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

PREGUNTAS = {
    "school": "Escuela (GP = Gabriel Pereira, MS = Mousinho da Silveira)",
    "address": "Zona donde vive (U = urbana, R = rural)",
    "famsize": "Tamaño de familia (LE3 = 3 o menos, GT3 = más de 3)",
    "Pstatus": "Padres (T = viven juntos, A = separados)",
    "Mjob": "Trabajo de la madre (teacher, health, services, at_home, other)",
    "Fjob": "Trabajo del padre (teacher, health, services, at_home, other)",
    "reason": "Motivo de elegir la escuela (home, reputation, course, other)",
    "guardian": "Tutor legal (mother, father, other)",
    "schoolsup": "¿Recibe apoyo escolar extra? (yes/no)",
    "famsup": "¿Recibe apoyo de la familia para estudiar? (yes/no)",
    "paid": "¿Toma clases particulares de la materia? (yes/no)",
    "activities": "¿Hace actividades extracurriculares? (yes/no)",
    "nursery": "¿Fue a guardería? (yes/no)",
    "higher": "¿Quiere estudiar la universidad? (yes/no)",
    "internet": "¿Tiene internet en casa? (yes/no)",
    "age": "Edad (15-22)",
    "Medu": "Escolaridad de la madre (0 ninguna ... 4 universidad)",
    "Fedu": "Escolaridad del padre (0 ninguna ... 4 universidad)",
    "traveltime": "Tiempo de traslado (1 <15 min, 2 15-30, 3 30-60, 4 >1 h)",
    "studytime": "Horas de estudio por semana (1 <2 h, 2 2-5, 3 5-10, 4 >10)",
    "failures": "Materias reprobadas antes (0-3; 4 = cuatro o más)",
    "famrel": "Calidad de la relación familiar (1 muy mala ... 5 excelente)",
    "freetime": "Tiempo libre después de clases (1 muy poco ... 5 mucho)",
    "goout": "Salidas con amigos (1 muy pocas ... 5 muchas)",
    "absences": "Número de faltas (0-93)",
    "G1": "Calificación del 1er parcial (0-20) — deja vacío si aún no hay",
}

NOMBRES = {
    "school": "escuela", "address": "zona", "famsize": "tamaño de familia",
    "Pstatus": "situación de los padres", "Mjob": "trabajo de la madre",
    "Fjob": "trabajo del padre", "reason": "motivo de elegir escuela",
    "guardian": "tutor legal", "schoolsup": "apoyo escolar extra",
    "famsup": "apoyo familiar", "paid": "clases particulares",
    "activities": "actividades extracurriculares", "nursery": "guardería",
    "higher": "quiere estudiar universidad", "internet": "internet en casa",
    "age": "edad", "Medu": "escolaridad de la madre", "Fedu": "escolaridad del padre",
    "traveltime": "tiempo de traslado", "studytime": "horas de estudio",
    "failures": "materias reprobadas antes", "famrel": "relación familiar",
    "freetime": "tiempo libre", "goout": "salidas con amigos", "absences": "faltas",
    "G1": "calificación del 1er parcial",
}


class ErrorEntrada(ValueError):
    """Error en los datos del alumno (faltan campos o hay valores fuera de rango)."""


def cargar_paquete(ruta=C.MODELO_FINAL):
    if not Path(ruta).exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Primero entrena con:  python src/experimentos.py")
    return joblib.load(ruta)


def validar(alumno: dict, columnas: list[str]) -> dict:
    """Revisa que estén todos los campos y que cada valor sea válido."""
    faltan = [c for c in columnas if c not in alumno or alumno[c] in (None, "")]
    if faltan:
        raise ErrorEntrada(f"Faltan datos: {', '.join(faltan)}")
    limpio = {}
    for c in columnas:
        v = alumno[c]
        if c in C.RANGOS:
            try:
                v = int(v)
            except (TypeError, ValueError):
                raise ErrorEntrada(f"'{c}' debe ser un número entero, llegó: {v!r}")
            lo, hi = C.RANGOS[c]
            if not lo <= v <= hi:
                raise ErrorEntrada(f"'{c}' = {v} está fuera del rango válido [{lo}, {hi}]")
        else:
            v = str(v).strip()
            if v not in C.VALORES[c]:
                raise ErrorEntrada(f"'{c}' = {v!r} no es válido. Opciones: {C.VALORES[c]}")
        limpio[c] = v
    return limpio


def predecir(alumno: dict, paquete=None) -> dict:
    """Procesa un alumno y regresa el resultado como diccionario."""
    paquete = paquete or cargar_paquete()
    tiene_g1 = alumno.get("G1") not in (None, "")
    esc = "E2_con_primer_parcial" if tiene_g1 else "E1_alerta_temprana"
    info = paquete[esc]
    datos = validar(alumno, info["columnas"])
    X = pd.DataFrame([datos], columns=info["columnas"])
    prob = float(info["modelo"].predict_proba(X)[0, 1])
    en_riesgo = prob >= info["umbral"]

    # Explicación local: cambiamos UNA variable a su valor típico (alumno que
    # aprueba) y vemos cuánto baja la probabilidad.
    factores = []
    for c in info["columnas"]:
        tipico = info["tipicos"][c]
        if datos[c] == tipico:
            continue
        X2 = X.copy()
        X2[c] = tipico
        delta = prob - float(info["modelo"].predict_proba(X2)[0, 1])
        if delta > 0.005:
            factores.append({"variable": c, "nombre": NOMBRES[c], "valor": datos[c],
                             "valor_tipico": tipico, "baja_probabilidad": round(delta, 3)})
    factores.sort(key=lambda f: f["baja_probabilidad"], reverse=True)

    advertencias = []
    for c in info["columnas"]:
        if c in info.get("rango_visto", {}):
            lo, hi = info["rango_visto"][c]
            if not lo <= datos[c] <= hi:
                advertencias.append(
                    f"{NOMBRES[c]} = {datos[c]} está fuera de lo visto al entrenar "
                    f"({lo}-{hi}); la predicción es poco confiable")

    resultado = {
        "advertencias": advertencias,
        "escenario": esc,
        "modelo": info["nombre"],
        "probabilidad_reprobar": round(prob, 3),
        "umbral": info["umbral"],
        "en_riesgo": bool(en_riesgo),
        "prioridad": ("ALTA" if prob >= C.PRIORIDAD_ALTA else "MEDIA") if en_riesgo else "sin alerta",
        "factores_principales": factores[:3],
    }
    if tiene_g1:  # en E2 mostramos también la regla simple (rindió igual)
        resultado["regla_simple_G1_menor_10"] = bool(datos["G1"] < C.UMBRAL_APROBATORIO)
    return resultado


def imprimir(res: dict, titulo: str = ""):
    linea = "=" * 62
    print(linea)
    if titulo:
        print(f"  {titulo}")
    print(f"  Escenario : {res['escenario']}  (modelo: {res['modelo']})")
    print(f"  Probabilidad estimada de reprobar: {res['probabilidad_reprobar']:.1%}"
          f"   (umbral de alerta: {res['umbral']:.0%})")
    if res["en_riesgo"]:
        print(f"  RESULTADO : >>> EN RIESGO <<<  prioridad {res['prioridad']} "
              "-> canalizar a tutoría para revisión")
    else:
        print("  RESULTADO : sin riesgo detectado (seguimiento normal)")
    if "regla_simple_G1_menor_10" in res:
        txt = "sí" if res["regla_simple_G1_menor_10"] else "no"
        print(f"  Regla simple (parcial 1 < 10): {txt}")
    if res["factores_principales"]:
        print("  Factores que más suben la probabilidad:")
        for f in res["factores_principales"]:
            print(f"    - {f['nombre']}: {f['valor']} (típico: {f['valor_tipico']}) "
                  f"-> si fuera típico bajaría {f['baja_probabilidad']:.1%}")
    for adv in res.get("advertencias", []):
        print(f"  ADVERTENCIA: {adv}")
    print("  Nota: es un apoyo para el tutor; la decisión final es humana.")
    print(linea)


def modo_interactivo():
    print("Captura de datos del alumno (Enter vacío solo se permite en G1).")
    alumno = {}
    for campo, texto in PREGUNTAS.items():
        while True:
            v = input(f"  {texto}: ").strip()
            if v == "" and campo != "G1":
                print("    Este dato es obligatorio.")
                continue
            alumno[campo] = v if v != "" else None
            break
    return alumno


def main(argv=None):
    ap = argparse.ArgumentParser(description="Alerta temprana de riesgo académico")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--json", help="archivo JSON con los datos de un alumno")
    g.add_argument("--interactivo", action="store_true", help="capturar datos por consola")
    g.add_argument("--demo", action="store_true", help="correr todos los ejemplos de ejemplos/")
    args = ap.parse_args(argv)
    paquete = cargar_paquete()

    if args.demo:
        for ruta in sorted((C.RAIZ / "ejemplos").glob("*.json")):
            alumno = json.loads(ruta.read_text(encoding="utf-8"))
            nota = alumno.pop("_nota", "")
            try:
                imprimir(predecir(alumno, paquete), f"{ruta.name}  {nota}")
            except ErrorEntrada as e:
                print("=" * 62)
                print(f"  {ruta.name}  {nota}")
                print(f"  ENTRADA RECHAZADA: {e}")
                print("=" * 62)
        return 0

    alumno = (json.loads(Path(args.json).read_text(encoding="utf-8")) if args.json
              else modo_interactivo())
    alumno.pop("_nota", None)
    try:
        imprimir(predecir(alumno, paquete))
    except ErrorEntrada as e:
        print(f"ENTRADA RECHAZADA: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
