# train_predict.py
# -------------------------------------------------
# 1) Lee del grafo los acumulados al corte 21 y al cierre.
# 2) Calcula la diferencia (cierre - corte21) por entidad y periodo.
# 3) Crea features temporales (año, mes, lags, rolling).
# 4) Separa en TRAIN/VALIDACIÓN (histórico) y TEST (últimos meses).
# 5) Entrena un XGBoost y evalúa con validación temporal y test.
# 6) Reconstruye el cierre predicho: cierre_hat = corte21 + diff_hat.
# 7) Grafica real vs predicho por entidad.
# 8) Escribe las predicciones de vuelta al grafo.
# -------------------------------------------------

import os
from math import sqrt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from neo4j import GraphDatabase
from xgboost import XGBRegressor

# ============================
# 🔹 Métricas simples (sin sklearn)
# ============================

def mean_absolute_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))

def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))

def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1 - ss_res / ss_tot)

# ============================
# 🔹 Conexión Neo4j
# ============================

load_dotenv()
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")),
    database="achdb"
)

def run_df(query, params=None):
    """Ejecuta un query Cypher y devuelve el resultado como DataFrame."""
    with driver.session() as s:
        return pd.DataFrame(s.run(query, params or {}).data())

# ============================
# 🔹 Queries: corte21 y cierre mensual
# ============================

Q_CORTE21 = """
MATCH (e:Entidad)-[:REALIZA]->(t:Transaccion {es_corte21:true})-[:EN_PERIODO]->(p:Periodo)
RETURN p.id AS periodo,
       e.codEF AS cod_ef,
       SUM(t.cantidad) AS corte21
"""

Q_CIERRE = """
MATCH (e:Entidad)-[:REALIZA]->(t:Transaccion {es_cierre:true})-[:EN_PERIODO]->(p:Periodo)
RETURN p.id AS periodo,
       e.codEF AS cod_ef,
       SUM(t.cantidad) AS cierre_mes
"""

# ============================
# 🔹 Construcción del dataset de diferencias
# ============================

def build_dataset():
    """
    Construye el dataset tabular que se usará para entrenar el modelo:
      - Lee corte21 y cierre desde el grafo
      - Hace join por entidad y periodo
      - Calcula diferencia = cierre_mes - corte21
      - Crea variables temporales (año, mes) y lags/rolling de la diferencia.
    """
    corte21 = run_df(Q_CORTE21)
    cierre = run_df(Q_CIERRE)

    if corte21.empty or cierre.empty:
        raise ValueError("No hay datos suficientes de corte21 o cierre en el grafo.")

    corte21["corte21"] = pd.to_numeric(corte21["corte21"], errors="coerce")
    cierre["cierre_mes"] = pd.to_numeric(cierre["cierre_mes"], errors="coerce")

    df = corte21.merge(cierre, on=["cod_ef", "periodo"], how="inner")
    df = df.dropna(subset=["corte21", "cierre_mes"])

    df["diferencia"] = df["cierre_mes"] - df["corte21"]

    df = df.sort_values(["cod_ef", "periodo"])

    df["anio"] = df["periodo"].str.slice(0, 4).astype(int)
    df["mes"] = df["periodo"].str.slice(5, 7).astype(int)

    df["diff_lag1"] = df.groupby("cod_ef")["diferencia"].shift(1)
    df["diff_roll3"] = (
        df.groupby("cod_ef")["diferencia"]
          .shift(1)
          .rolling(3)
          .mean()
    )

    df = df.dropna(subset=["diff_lag1", "diff_roll3"])

    return df

# ============================
# 🔹 Helper para splits temporales sin sklearn
# ============================

def time_series_splits(n_samples, n_splits=3):
    """
    Genera índices (train_idx, val_idx) respetando el orden temporal.
    Similar a TimeSeriesSplit pero casero.
    """
    if n_samples <= n_splits + 1:
        # Con muy pocos datos, devolvemos un solo split simple
        yield np.arange(0, n_samples - 1), np.arange(n_samples - 1, n_samples)
        return

    fold_size = n_samples // (n_splits + 1)
    for k in range(n_splits):
        train_end = fold_size * (k + 1)
        val_end = fold_size * (k + 2)
        if k == n_splits - 1:
            val_end = n_samples  # el último fold llega hasta el final del train/val

        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        if len(val_idx) == 0:
            continue
        yield train_idx, val_idx

# ============================
# 🔹 Entrenamiento y validación temporal
# ============================

def train_model(df):
    """
    Entrena un modelo XGBoost para predecir la diferencia (cierre - corte21).
    Separa:
      - TRAIN/VALIDACIÓN: todos los periodos menos los últimos 3.
      - TEST: últimos 3 periodos.
    Hace validación temporal sobre TRAIN/VALIDACIÓN y luego evalúa en TEST.
    """
    features = ["corte21", "anio", "mes", "diff_lag1", "diff_roll3"]

    # Orden global (primero por periodo, luego por entidad)
    df = df.sort_values(["periodo", "cod_ef"]).reset_index(drop=True)

    # Selección de periodos de TEST (últimos 3 meses, si existen)
    unique_periods = sorted(df["periodo"].unique())
    if len(unique_periods) > 3:
        test_periods = unique_periods[-3:]
    else:
        test_periods = [unique_periods[-1]]

    df["is_test"] = df["periodo"].isin(test_periods)

    df_trainval = df[~df["is_test"]].reset_index(drop=True)
    df_test = df[df["is_test"]].reset_index(drop=True)

    X_trainval = df_trainval[features].to_numpy(dtype=float)
    y_trainval = df_trainval["diferencia"].to_numpy(dtype=float)

    print("=== Validación temporal sobre TRAIN (histórico) ===")
    for fold, (train_idx, val_idx) in enumerate(time_series_splits(len(df_trainval), n_splits=3), start=1):
        X_train, X_val = X_trainval[train_idx], X_trainval[val_idx]
        y_train, y_val = y_trainval[train_idx], y_trainval[val_idx]

        model = XGBRegressor(
            n_estimators=700,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=7
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        mae = mean_absolute_error(y_val, y_pred)
        rmse = sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)

        print(f"Fold {fold} → MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.2f}")

    # Modelo final entrenado con todo el histórico de TRAIN/VAL
    final_model = XGBRegressor(
        n_estimators=700,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=7
    )
    final_model.fit(X_trainval, y_trainval)

    # Predicciones para TODO el dataframe (train+val+test)
    df = df.copy()
    df["diff_hat"] = final_model.predict(df[features].to_numpy(dtype=float))
    df["cierre_hat"] = df["corte21"] + df["diff_hat"]

    # Evaluación explícita en TEST
    df_test = df[df["is_test"]].copy()
    if not df_test.empty:
        y_test_diff = df_test["diferencia"].to_numpy(dtype=float)
        y_test_diff_hat = df_test["diff_hat"].to_numpy(dtype=float)

        mae_diff = mean_absolute_error(y_test_diff, y_test_diff_hat)
        rmse_diff = sqrt(mean_squared_error(y_test_diff, y_test_diff_hat))
        r2_diff = r2_score(y_test_diff, y_test_diff_hat)

        y_test_cierre = df_test["cierre_mes"].to_numpy(dtype=float)
        y_test_cierre_hat = df_test["cierre_hat"].to_numpy(dtype=float)

        mae_cierre = mean_absolute_error(y_test_cierre, y_test_cierre_hat)
        rmse_cierre = sqrt(mean_squared_error(y_test_cierre, y_test_cierre_hat))
        r2_cierre = r2_score(y_test_cierre, y_test_cierre_hat)

        print("\n=== Evaluación en TEST (últimos periodos) ===")
        print(f"TEST (diferencia) → MAE={mae_diff:.2f}, RMSE={rmse_diff:.2f}, R²={r2_diff:.2f}")
        print(f"TEST (cierre)     → MAE={mae_cierre:.2f}, RMSE={rmse_cierre:.2f}, R²={r2_cierre:.2f}")
        print("Periodos en TEST:", sorted(df_test['periodo'].unique()))

    return final_model, df, features

# ============================
# 🔹 Comparación real vs predicho por entidad
# ============================

def comparar_entidad(df, cod_ef):
    """
    Para una entidad específica:
      - Grafica el cierre real vs cierre predicho por periodo.
      - Muestra tabla detallada con corte21, cierre real, cierre predicho,
        diferencia real, diferencia predicha y errores.
    """
    subset = df[df["cod_ef"] == cod_ef].copy()
    if subset.empty:
        print(f"⚠️ No hay datos para la entidad {cod_ef}")
        return

    subset = subset.sort_values("periodo")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=subset["periodo"],
        y=subset["cierre_mes"],
        mode="lines+markers",
        name="Cierre real"
    ))
    fig.add_trace(go.Scatter(
        x=subset["periodo"],
        y=subset["cierre_hat"],
        mode="lines+markers",
        name="Cierre predicho"
    ))

    fig.update_layout(
        title=f"Entidad {cod_ef}: Cierre real vs cierre predicho",
        xaxis_title="Periodo",
        yaxis_title="Transacciones",
        template="plotly_white",
        width=1000,
        height=500
    )

    fig.show()

    tabla = subset[["periodo", "corte21", "cierre_mes",
                    "cierre_hat", "diferencia", "diff_hat"]].copy()
    tabla["error_diff"] = tabla["diferencia"] - tabla["diff_hat"]
    tabla["error_cierre"] = tabla["cierre_mes"] - tabla["cierre_hat"]

    print(f"\n📊 Comparación real vs predicho – Entidad {cod_ef}")
    print(tabla.to_string(index=False))

# ============================
# 🔹 Escribir predicciones al grafo
# ============================

Q_WRITE_PRED = """
MATCH (e:Entidad {codEF:$cod_ef})
MATCH (p:Periodo {id:$periodo})
MERGE (pr:PrediccionDiferencia {codEF:$cod_ef, periodo:$periodo})
SET pr.corte21        = $corte21,
    pr.cierre_real    = $cierre_real,
    pr.cierre_hat     = $cierre_hat,
    pr.diff_real      = $diff_real,
    pr.diff_hat       = $diff_hat,
    pr.ts             = datetime()
MERGE (e)-[:TIENE_PREDICCION]->(pr)
MERGE (pr)-[:PARA_PERIODO]->(p)
"""

def escribir_predicciones_en_grafo(df):
    """
    Recorre el DataFrame de predicciones y persiste,
    para cada entidad-periodo, un nodo PrediccionDiferencia
    conectado a la Entidad y al Periodo.
    """
    with driver.session(database="achdb") as s:
        for row in df.itertuples(index=False):
            s.run(
                Q_WRITE_PRED,
                {
                    "cod_ef": row.cod_ef,
                    "periodo": row.periodo,
                    "corte21": float(row.corte21),
                    "cierre_real": float(row.cierre_mes),
                    "cierre_hat": float(row.cierre_hat),
                    "diff_real": float(row.diferencia),
                    "diff_hat": float(row.diff_hat),
                }
            )
    print("✅ Predicciones escritas en el grafo (PrediccionDiferencia).")

# ============================
# 🔹 MAIN
# ============================

if __name__ == "__main__":
    # 1) Construir dataset de diferencias a partir del grafo
    df = build_dataset()

    # 2) Entrenar modelo y obtener df con columnas predichas
    model, df_pred, features = train_model(df)

    # 3) Comparar para algunas entidades (ajusta la lista según necesites)
    for e in ["2101", "2104", "2106"]:
        comparar_entidad(df_pred, e)

    # 4) Guardar las predicciones en el grafo
    escribir_predicciones_en_grafo(df_pred)

