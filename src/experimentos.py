"""Experimentos completos del proyecto.

Ejecutar desde la raíz del proyecto:
    python src/experimentos.py

Hace, en este orden:
 1. Exploración básica de los datos.
 2. División estratificada 75 % entrenamiento / 25 % prueba (semilla 42).
 3. Para cada escenario (E1 sin calificaciones, E2 con primer parcial):
    líneas base + KNN + SVM + red neuronal; ajuste de hiperparámetros con
    validación cruzada SOLO en entrenamiento; evaluación UNA vez en prueba.
 4. Estabilidad: repite todo con 20 divisiones distintas.
 5. Ablación: ¿cuánto se pierde al quitar variables sensibles?
 6. Revisión de sesgos por grupo (sexo, escuela, zona).
 7. Importancia de variables (permutación).
 8. Guarda el modelo final para el prototipo.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, fbeta_score,
                             precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)

import config as C
import graficas as G
from datos import cargar_datos, columnas_entrada
from modelos import ajustar_umbral, lineas_base, modelos_y_rejillas

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

NOMBRES_ES = {
    "school": "Escuela", "sex": "Sexo", "age": "Edad", "address": "Zona (urbana/rural)",
    "famsize": "Tamaño de familia", "Pstatus": "Padres viven juntos",
    "Medu": "Escolaridad de la madre", "Fedu": "Escolaridad del padre",
    "Mjob": "Trabajo de la madre", "Fjob": "Trabajo del padre",
    "reason": "Motivo de elegir la escuela", "guardian": "Tutor legal",
    "traveltime": "Tiempo de traslado", "studytime": "Horas de estudio",
    "failures": "Materias reprobadas antes", "schoolsup": "Apoyo escolar extra",
    "famsup": "Apoyo familiar", "paid": "Clases particulares",
    "activities": "Actividades extracurriculares", "nursery": "Fue a guardería",
    "higher": "Quiere estudiar universidad", "internet": "Internet en casa",
    "romantic": "Relación sentimental", "famrel": "Relación familiar",
    "freetime": "Tiempo libre", "goout": "Salidas con amigos",
    "Dalc": "Alcohol entre semana", "Walc": "Alcohol fin de semana",
    "health": "Salud", "absences": "Faltas", "G1": "Calificación parcial 1",
}


def metricas(y, pred, proba=None) -> dict:
    vn, fp, fn, vp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=C.BETA, zero_division=0),
        "VP": int(vp), "FP": int(fp), "VN": int(vn), "FN": int(fn),
    }
    m["roc_auc"] = (roc_auc_score(y, proba) if proba is not None
                    and len(np.unique(proba)) > 2 else np.nan)
    return m


def entrenar_modelo(nombre, pipe, rejilla, X_ent, y_ent, semilla=C.SEMILLA):
    """GridSearch con CV estratificada en entrenamiento + ajuste del umbral.

    Los hiperparámetros se eligen por "average precision" (no depende del
    umbral); después se elige el umbral que maximiza F2.
    """
    cv = StratifiedKFold(C.FOLDS_CV, shuffle=True, random_state=semilla)
    busqueda = GridSearchCV(pipe, rejilla, scoring="average_precision", cv=cv, n_jobs=-1)
    busqueda.fit(X_ent, y_ent)
    mejor = busqueda.best_estimator_
    umbral, cv_f2 = ajustar_umbral(clone(mejor), X_ent, y_ent, semilla)
    return mejor, umbral, busqueda.best_params_, cv_f2


def main():
    t0 = time.time()
    C.FIGURAS.mkdir(parents=True, exist_ok=True)
    C.MODELOS.mkdir(parents=True, exist_ok=True)
    resumen = {"semilla": C.SEMILLA, "proporcion_prueba": C.PROPORCION_PRUEBA}

    # ------------------------------------------------------------ 1. datos
    df = cargar_datos()
    y = df["riesgo"]
    print(f"Datos: {df.shape[0]} alumnos, {df.shape[1] - 1} columnas originales")
    print(f"Faltantes: {int(df.isna().sum().sum())} | duplicados: {int(df.duplicated().sum())}")
    print(f"En riesgo (G3<10): {int(y.sum())} ({y.mean():.1%})")
    resumen["datos"] = {
        "n": int(len(df)), "en_riesgo": int(y.sum()), "tasa_riesgo": float(y.mean()),
        "G3_igual_0": int((df.G3 == 0).sum()),
        "faltantes": int(df.isna().sum().sum()), "duplicados": int(df.duplicated().sum()),
        "tasa_riesgo_por_escuela": df.groupby("school")["riesgo"].mean().round(3).to_dict(),
        "corr_G1_G3": float(df[["G1", "G3"]].corr().iloc[0, 1]),
        "corr_G2_G3": float(df[["G2", "G3"]].corr().iloc[0, 1]),
    }
    G.distribucion_clases(df["G3"], C.UMBRAL_APROBATORIO, C.FIGURAS / "01_distribucion_G3.png")

    # ------------------------------------------------------------ 2. división
    idx_ent, idx_pru = train_test_split(df.index, test_size=C.PROPORCION_PRUEBA,
                                        stratify=y, random_state=C.SEMILLA)
    pd.DataFrame({"indice": df.index,
                  "conjunto": np.where(df.index.isin(idx_pru), "prueba", "entrenamiento")}
                 ).to_csv(C.RESULTADOS / "particion.csv", index=False)
    print(f"Entrenamiento: {len(idx_ent)} | Prueba: {len(idx_pru)} "
          f"(riesgo en prueba: {int(y[idx_pru].sum())})")
    resumen["particion"] = {"entrenamiento": len(idx_ent), "prueba": len(idx_pru),
                            "riesgo_entrenamiento": int(y[idx_ent].sum()),
                            "riesgo_prueba": int(y[idx_pru].sum())}

    filas, finales, config_mejores = [], {}, {}
    for esc, cfg in C.ESCENARIOS.items():
        print(f"\n===== Escenario {esc} =====")
        cols = columnas_entrada(esc, minimizado=True)
        X = df[cols]
        X_ent, X_pru, y_ent, y_pru = X.loc[idx_ent], X.loc[idx_pru], y[idx_ent], y[idx_pru]
        curvas, resultados_esc = [], {}

        for nombre, base in lineas_base(cfg["usa_G1"]).items():
            Xb_ent = df.loc[idx_ent] if "regla" in nombre else X_ent
            Xb_pru = df.loc[idx_pru] if "regla" in nombre else X_pru
            base.fit(Xb_ent, y_ent)
            pred = base.predict(Xb_pru)
            m = metricas(y_pru, pred)
            m.update(escenario=esc, modelo=nombre, umbral=np.nan, cv_f2=np.nan, params="-")
            filas.append(m)
            resultados_esc[nombre] = (base, pred)
            print(f"{nombre:28s} F2={m['f2']:.3f} F1={m['f1']:.3f} recall={m['recall']:.3f} precision={m['precision']:.3f}")

        for nombre, (pipe, rejilla) in modelos_y_rejillas(cols).items():
            mejor, umbral, params, cv_f2 = entrenar_modelo(nombre, pipe, rejilla, X_ent, y_ent)
            proba = mejor.predict_proba(X_pru)[:, 1]
            pred = (proba >= umbral).astype(int)
            m = metricas(y_pru, pred, proba)
            params_txt = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items())
            m.update(escenario=esc, modelo=nombre, umbral=umbral, cv_f2=cv_f2, params=params_txt)
            filas.append(m)
            resultados_esc[nombre] = (mejor, pred)
            fpr, tpr, _ = roc_curve(y_pru, proba)
            curvas.append((nombre, fpr, tpr, m["roc_auc"]))
            config_mejores.setdefault(esc, {})[nombre] = {"params": params, "umbral": umbral,
                                                          "cv_f2": cv_f2, "modelo": mejor}
            print(f"{nombre:28s} F2={m['f2']:.3f} F1={m['f1']:.3f} recall={m['recall']:.3f} "
                  f"precision={m['precision']:.3f} AUC={m['roc_auc']:.3f} | CV-F2={cv_f2:.3f} "
                  f"umbral={umbral} | {params_txt}")

        # Selección del modelo final: el de MEJOR F2 EN VALIDACIÓN CRUZADA
        # (entrenamiento). La prueba no se usa para elegir.
        elegido = max(config_mejores[esc], key=lambda n: config_mejores[esc][n]["cv_f2"])
        info = config_mejores[esc][elegido]
        print(f"--> Modelo elegido para {esc}: {elegido} (CV-F2 {info['cv_f2']:.3f})")
        finales[esc] = {"nombre": elegido, "modelo": info["modelo"], "umbral": info["umbral"],
                        "columnas": cols}

        # gráficas del escenario
        tabla = pd.DataFrame([f for f in filas if f["escenario"] == esc]).set_index("modelo")
        titulo_esc = ("E1 · Alerta temprana (sin calificaciones)" if not cfg["usa_G1"]
                      else "E2 · Después del primer parcial (con G1)")
        G.barras_agrupadas(tabla, ["accuracy", "precision", "recall", "f1", "f2"],
                           f"{titulo_esc} — métricas en prueba (n={len(idx_pru)})",
                           C.FIGURAS / f"02_metricas_{esc}.png")
        G.curvas_roc(curvas, f"Curvas ROC — {titulo_esc}", C.FIGURAS / f"03_roc_{esc}.png")
        cm = confusion_matrix(y_pru, resultados_esc[elegido][1], labels=[0, 1])
        G.matriz_confusion(cm, f"{elegido} — {esc.split('_')[0]}",
                           C.FIGURAS / f"04_matriz_{esc}.png")
        cm_b = confusion_matrix(y_pru, resultados_esc["Base: regla simple"][1], labels=[0, 1])
        G.matriz_confusion(cm_b, f"Regla simple — {esc.split('_')[0]}",
                           C.FIGURAS / f"04_matriz_regla_{esc}.png")

        # importancia por permutación sobre PRUEBA (modelo elegido)
        imp = permutation_importance(info["modelo"], X_pru, y_pru, scoring="roc_auc",
                                     n_repeats=30, random_state=C.SEMILLA, n_jobs=-1)
        orden = np.argsort(imp.importances_mean)[::-1][:10]
        imp_df = pd.DataFrame({"variable": [cols[i] for i in orden],
                               "nombre": [NOMBRES_ES[cols[i]] for i in orden],
                               "importancia_media": imp.importances_mean[orden],
                               "desv_std": imp.importances_std[orden]})
        imp_df.insert(0, "escenario", esc)
        imp_df.to_csv(C.RESULTADOS / f"importancia_{esc}.csv", index=False)
        G.barras_horizontales(imp_df["nombre"], imp_df["importancia_media"], imp_df["desv_std"],
                              f"Variables más influyentes — {elegido}, {esc.split('_')[0]}",
                              "Pérdida de AUC al revolver la variable", C.FIGURAS / f"05_importancia_{esc}.png")

    tabla_prueba = pd.DataFrame(filas)
    orden_cols = ["escenario", "modelo", "accuracy", "balanced_accuracy", "precision", "recall",
                  "f1", "f2", "roc_auc", "VP", "FP", "VN", "FN", "umbral", "cv_f2", "params"]
    tabla_prueba[orden_cols].round(4).to_csv(C.RESULTADOS / "metricas_prueba.csv", index=False)

    # ------------------------------------------------------------ 4-5. estabilidad + ablación
    print(f"\n===== Estabilidad: {C.REPETICIONES_ESTABILIDAD} divisiones distintas =====")
    filas_est = []
    for rep in range(C.REPETICIONES_ESTABILIDAD):
        semilla = 1000 + rep
        ie, ip = train_test_split(df.index, test_size=C.PROPORCION_PRUEBA, stratify=y,
                                  random_state=semilla)
        for esc, cfg in C.ESCENARIOS.items():
            regla = lineas_base(cfg["usa_G1"])["Base: regla simple"]
            pred = regla.predict(df.loc[ip])
            filas_est.append({"rep": rep, "escenario": esc, "modelo": "Base: regla simple",
                              "variables": "minimizadas", **metricas(y[ip], pred)})
            for nombre, info in config_mejores[esc].items():
                for minim in ([True, False] if nombre == finales[esc]["nombre"] else [True]):
                    cols = columnas_entrada(esc, minimizado=minim)
                    pipe = modelos_y_rejillas(cols)[nombre][0]
                    pipe.set_params(**info["params"])
                    if "modelo__random_state" in pipe.get_params():
                        pipe.set_params(modelo__random_state=semilla)
                    u, _ = ajustar_umbral(clone(pipe), df.loc[ie, cols], y[ie], semilla)
                    pipe.fit(df.loc[ie, cols], y[ie])
                    proba = pipe.predict_proba(df.loc[ip, cols])[:, 1]
                    filas_est.append({"rep": rep, "escenario": esc, "modelo": nombre,
                                      "variables": "minimizadas" if minim else "todas",
                                      **metricas(y[ip], (proba >= u).astype(int), proba)})
        print(f"  repetición {rep + 1}/{C.REPETICIONES_ESTABILIDAD} lista")
    est = pd.DataFrame(filas_est)
    est.to_csv(C.RESULTADOS / "estabilidad_detalle.csv", index=False)
    est_res = (est.groupby(["escenario", "modelo", "variables"])[["f2", "f1", "recall", "precision", "roc_auc"]]
               .agg(["mean", "std"]).round(4))
    est_res.columns = [f"{a}_{b}" for a, b in est_res.columns]
    est_res.reset_index().to_csv(C.RESULTADOS / "estabilidad_resumen.csv", index=False)
    print(est_res)
    for esc in C.ESCENARIOS:
        sub = est[(est.escenario == esc) & (est.variables == "minimizadas")]
        datos = {n: sub[sub.modelo == n]["f2"].tolist()
                 for n in ["Base: regla simple", "KNN", "SVM", "Red neuronal (MLP)"]}
        G.cajas_estabilidad(datos, f"F2 en 20 divisiones distintas — {esc.split('_')[0]}",
                            C.FIGURAS / f"06_estabilidad_{esc}.png")

    # ------------------------------------------------------------ 6. sesgos por grupo
    print("\n===== Revisión de sesgos (predicciones fuera de muestra, CV 5 pliegues) =====")
    filas_sesgo = []
    for esc, fin in finales.items():
        cols = fin["columnas"]
        cv = StratifiedKFold(C.FOLDS_CV, shuffle=True, random_state=C.SEMILLA)
        proba = cross_val_predict(clone(fin["modelo"]), df[cols], y, cv=cv,
                                  method="predict_proba")[:, 1]
        pred = (proba >= fin["umbral"]).astype(int)
        for var, etiquetas in [("sex", {"F": "Mujeres", "M": "Hombres"}),
                               ("school", {"GP": "Escuela GP", "MS": "Escuela MS"}),
                               ("address", {"U": "Urbana", "R": "Rural"})]:
            for valor, etiqueta in etiquetas.items():
                mask = (df[var] == valor).to_numpy()
                yt, yp = y[mask].to_numpy(), pred[mask]
                vn, fp, fn, vp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
                filas_sesgo.append({
                    "escenario": esc, "variable": var, "grupo": etiqueta, "n": int(mask.sum()),
                    "riesgo_real": yt.mean(), "marcados_en_riesgo": yp.mean(),
                    "recall": vp / (vp + fn) if vp + fn else np.nan,
                    "tasa_fp": fp / (fp + vn) if fp + vn else np.nan,
                    "precision": vp / (vp + fp) if vp + fp else np.nan,
                })
    sesgo = pd.DataFrame(filas_sesgo).round(4)
    sesgo.to_csv(C.RESULTADOS / "sesgos_por_grupo.csv", index=False)
    print(sesgo.to_string(index=False))
    for esc in C.ESCENARIOS:
        G.barras_grupos(sesgo[sesgo.escenario == esc].reset_index(drop=True),
                        f"Desempeño por grupo — {finales[esc]['nombre']}, {esc.split('_')[0]}",
                        C.FIGURAS / f"07_sesgos_{esc}.png")

    # ------------------------------------------------------------ 6b. mitigación probada
    # ¿Qué pasa si además quitamos "escuela" y "zona", que concentran la
    # diferencia entre grupos? Misma configuración, predicción fuera de muestra.
    filas_mit = []
    for esc, fin in finales.items():
        for etiqueta, quitar in [("modelo final", []), ("sin escuela ni zona", ["school", "address"])]:
            cols = [c for c in fin["columnas"] if c not in quitar]
            pipe = modelos_y_rejillas(cols)[fin["nombre"]][0]
            pipe.set_params(**config_mejores[esc][fin["nombre"]]["params"])
            u, _ = ajustar_umbral(clone(pipe), df.loc[idx_ent, cols], y[idx_ent])
            cv = StratifiedKFold(C.FOLDS_CV, shuffle=True, random_state=C.SEMILLA)
            proba = cross_val_predict(pipe, df[cols], y, cv=cv, method="predict_proba")[:, 1]
            pred = (proba >= u).astype(int)
            fila = {"escenario": esc, "version": etiqueta, "umbral": u,
                    **{k: v for k, v in metricas(y, pred, proba).items()
                       if k in ("f2", "f1", "recall", "precision", "roc_auc")}}
            for valor in ["GP", "MS"]:
                mask = (df["school"] == valor).to_numpy()
                vn, fp, fn, vp = confusion_matrix(y[mask], pred[mask], labels=[0, 1]).ravel()
                fila[f"tasa_fp_{valor}"] = fp / (fp + vn)
                fila[f"recall_{valor}"] = vp / (vp + fn)
            filas_mit.append(fila)
    mit = pd.DataFrame(filas_mit).round(4)
    mit.to_csv(C.RESULTADOS / "mitigacion_sesgo.csv", index=False)
    print("\n===== Mitigación: quitar escuela y zona =====")
    print(mit.to_string(index=False))

    # ------------------------------------------------------------ objetivos
    objetivos = {}
    for esc, obj in C.OBJETIVOS.items():
        t = tabla_prueba[tabla_prueba.escenario == esc].set_index("modelo")
        fin = finales[esc]["nombre"]
        e = est[(est.escenario == esc) & (est.variables == "minimizadas")].groupby("modelo")
        objetivos[esc] = {
            "modelo": fin,
            "recall_prueba": round(float(t.loc[fin, "recall"]), 4),
            "recall_min": obj["recall_min"],
            "cumple_recall": bool(t.loc[fin, "recall"] >= obj["recall_min"]),
            "f2_modelo_prueba": round(float(t.loc[fin, "f2"]), 4),
            "f2_regla_prueba": round(float(t.loc["Base: regla simple", "f2"]), 4),
            "supera_regla_prueba": bool(t.loc[fin, "f2"] > t.loc["Base: regla simple", "f2"]),
            "f2_modelo_promedio20": round(float(e["f2"].mean()[fin]), 4),
            "f2_regla_promedio20": round(float(e["f2"].mean()["Base: regla simple"]), 4),
            "supera_regla_promedio20": bool(e["f2"].mean()[fin] > e["f2"].mean()["Base: regla simple"]),
        }
    resumen["objetivos"] = objetivos
    print("\n===== Objetivos =====")
    print(json.dumps(objetivos, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------ 7b. niveles de prioridad
    # ¿Qué tan seguido acierta el modelo en cada nivel? (conjunto de prueba)
    filas_niv = []
    for esc, fin in finales.items():
        proba = fin["modelo"].predict_proba(df.loc[idx_pru, fin["columnas"]])[:, 1]
        nivel = np.where(proba >= C.PRIORIDAD_ALTA, "ALTA",
                         np.where(proba >= fin["umbral"], "MEDIA", "sin alerta"))
        for n in ["ALTA", "MEDIA", "sin alerta"]:
            m = nivel == n
            filas_niv.append({"escenario": esc, "nivel": n, "alumnos": int(m.sum()),
                              "realmente_en_riesgo": int(y[idx_pru][m].sum()),
                              "proporcion_en_riesgo": round(float(y[idx_pru][m].mean()), 4) if m.any() else np.nan})
    niv = pd.DataFrame(filas_niv)
    niv.to_csv(C.RESULTADOS / "niveles_prioridad.csv", index=False)
    print("\n===== Niveles de prioridad (prueba) =====")
    print(niv.to_string(index=False))

    # ------------------------------------------------------------ 8. guardar modelo final
    # Se reentrena con TODOS los datos de entrenamiento (ya lo está) y se guarda.
    # "Valores típicos" = mediana (numéricas) o moda (categóricas) de los alumnos
    # de ENTRENAMIENTO que aprobaron. El prototipo los usa para explicar cada
    # predicción ("¿qué pasaría si esta variable fuera típica?").
    aprobados = df.loc[idx_ent][y[idx_ent] == 0]
    tipicos = {c: (int(aprobados[c].median()) if c in C.NUMERICAS else aprobados[c].mode()[0])
               for c in C.CATEGORICAS + C.NUMERICAS}
    # Rango visto en entrenamiento: sirve para avisar cuando un alumno nuevo
    # trae valores que el modelo nunca vio (predicción poco confiable).
    vistos = {c: (int(df.loc[idx_ent, c].min()), int(df.loc[idx_ent, c].max()))
              for c in C.NUMERICAS}
    paquete = {esc: {"nombre": f["nombre"], "modelo": f["modelo"], "umbral": f["umbral"],
                     "columnas": f["columnas"], "tipicos": tipicos, "rango_visto": vistos}
               for esc, f in finales.items()}
    joblib.dump(paquete, C.MODELO_FINAL)
    resumen["modelos_finales"] = {esc: {"nombre": f["nombre"], "umbral": f["umbral"],
                                        "params": {k.split("__")[-1]: str(v) for k, v in
                                                   config_mejores[esc][f["nombre"]]["params"].items()},
                                        "n_variables": len(f["columnas"])}
                                  for esc, f in finales.items()}
    resumen["tiempo_segundos"] = round(time.time() - t0, 1)
    with open(C.RESULTADOS / "resumen.json", "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, ensure_ascii=False, indent=2)
    print(f"\nListo en {resumen['tiempo_segundos']} s. Modelo guardado en {C.MODELO_FINAL}")


if __name__ == "__main__":
    main()
