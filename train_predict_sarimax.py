# train_predict_sarima.py
# ---------------------------------------------
# 1) Lee del grafo los acumulados de transacciones al corte 21 y al cierre
# 2) Calcula la diferencia (cierre - corte21) por entidad y periodo
# 3) Construye features (mes, lags, rolling)
# 4) Entrena, POR ENTIDAD, modelos SARIMAX con exógenas
# 5) Reconstruye: cierre_hat = corte21 + diff_hat
# 6) Gráficos y tablas real vs predicho por entidad (Plotly)
# 7) Escribe predicciones al grafo.
# ---------------------------------------------

import os
from math import sqrt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from neo4j import GraphDatabase
from statsmodels.tsa.statespace.sarimax import SARIMAX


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
# 🔹 Dataset
# ============================

def build_dataset():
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

    # Periodo 'YYYY-MM'
    df["anio"] = df["periodo"].str.slice(0, 4).astype(int)
    df["mes"] = df["periodo"].str.slice(5, 7).astype(int)

    # Lags/rolling sobre la diferencia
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
# 🔹 Helpers
# ============================

def drop_constant_columns(X: np.ndarray, feature_names: list[str], cod_ef: str):
    """
    Remueve columnas constantes dentro de una entidad (ej: anio=2024 en todo el sub).
    Retorna X_filtrado, nombres_filtrados.
    """
    keep_idx = []
    const_cols = []
    for j, name in enumerate(feature_names):
        col = X[:, j]
        # constante si min==max
        if np.nanmin(col) == np.nanmax(col):
            const_cols.append(name)
        else:
            keep_idx.append(j)

    if const_cols:
        print(f"⚠️ Entidad {cod_ef}: columnas constantes en exog: {const_cols}")

    if not keep_idx:
        return None, None  # no quedó ninguna variable útil

    X2 = X[:, keep_idx]
    names2 = [feature_names[j] for j in keep_idx]
    return X2, names2


# ============================
# 🔹 Entrenamiento SARIMAX por entidad
# ============================

def train_sarima(df):
    """
    Entrena SARIMAX por entidad para predecir 'diferencia'.
    TEST: últimos 3 periodos (si hay suficientes datos).
    Predicción correcta: in-sample + out-of-sample con get_forecast.
    """
    # Nota: 'anio' suele ser constante por entidad si solo tienes un año -> se removerá.
    feature_names = ["corte21", "anio", "mes", "diff_lag1", "diff_roll3"]

    df_pred = df.copy()
    df_pred["diff_hat"] = np.nan
    df_pred["cierre_hat"] = np.nan

    all_y_test = []
    all_y_pred = []

    fitted_entities = 0

    for cod_ef, sub in df.groupby("cod_ef"):
        sub = sub.sort_values("periodo")
        n = len(sub)

        # con SARIMAX + exog, menos de ~8 puntos suele ser frágil
        if n < 8:
            continue

        X_full = sub[feature_names].astype(float).values
        y_full = sub["diferencia"].astype(float).values

        # Quitamos columnas constantes por entidad
        X_full2, names2 = drop_constant_columns(X_full, feature_names, cod_ef)
        if X_full2 is None:
            continue

        # TEST horizonte: 3 meses, pero no te comas todo el train
        test_horizon = 3 if n >= 10 else max(2, n // 4)  # regla defensiva
        train_n = n - test_horizon
        if train_n < 6:
            continue

        X_train = X_full2[:train_n]
        y_train = y_full[:train_n]
        X_test  = X_full2[train_n:]
        y_test  = y_full[train_n:]

        # Ajuste SARIMAX
        try:
            model = SARIMAX(
                y_train,
                exog=X_train,
                order=(1, 0, 0),          # simple y estable
                seasonal_order=(0, 0, 0, 0),
                trend="c",               # intercepto (no metemos constante en exog)
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            res = model.fit(disp=False)
            fitted_entities += 1
        except Exception as e:
            print(f"⚠️ No se pudo ajustar SARIMAX para entidad {cod_ef}: {e}")
            continue

        # 1) In-sample: predicción sobre train
        try:
            ins = res.get_prediction(start=0, end=train_n - 1, exog=X_train)
            y_hat_train = ins.predicted_mean
        except Exception as e:
            print(f"⚠️ Entidad {cod_ef}: fallo predicción in-sample: {e}")
            continue

        # 2) Out-of-sample: forecast sobre test (EXOG debe ser (steps, k))
        try:
            fc = res.get_forecast(steps=test_horizon, exog=X_test)
            y_hat_test = fc.predicted_mean
        except Exception as e:
            print(f"⚠️ No se pudo predecir SARIMAX para entidad {cod_ef}: {e}")
            continue

        # y_hat_all: completo (train + test) alineado con sub
        y_hat_all = np.concatenate([y_hat_train, y_hat_test])

        # Guardar en df_pred
        df_pred.loc[sub.index, "diff_hat"] = y_hat_all
        df_pred.loc[sub.index, "cierre_hat"] = sub["corte21"].values + y_hat_all

        # Acumular métricas globales de test
        all_y_test.append(y_test)
        all_y_pred.append(np.array(y_hat_test))

    if fitted_entities == 0 or not all_y_test:
        raise ValueError("No se pudieron ajustar/predicir suficientes modelos SARIMAX para calcular TEST.")

    y_test_concat = np.concatenate(all_y_test)
    y_pred_concat = np.concatenate(all_y_pred)

    mae = float(np.mean(np.abs(y_test_concat - y_pred_concat)))
    rmse = float(sqrt(np.mean((y_test_concat - y_pred_concat) ** 2)))
    ss_res = float(np.sum((y_test_concat - y_pred_concat) ** 2))
    ss_tot = float(np.sum((y_test_concat - np.mean(y_test_concat)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    print("=== Evaluación global en TEST (últimos periodos por entidad) ===")
    print(f"TEST → MAE={mae:,.2f}, RMSE={rmse:,.2f}, R²={r2:.2f}")
    print(f"Entidades ajustadas: {fitted_entities}")

    return df_pred, mae, rmse, r2


# ============================
# 🔹 Comparación por entidad
# ============================

def comparar_entidad(df_pred, cod_ef):
    subset = df_pred[df_pred["cod_ef"] == cod_ef].copy()
    if subset.empty:
        print(f"⚠️ No hay datos para la entidad {cod_ef}")
        return

    subset = subset.sort_values("periodo")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=subset["periodo"], y=subset["cierre_mes"], mode="lines+markers", name="Cierre real"))
    fig.add_trace(go.Scatter(x=subset["periodo"], y=subset["cierre_hat"], mode="lines+markers", name="Cierre predicho"))

    fig.update_layout(
        title=f"Entidad {cod_ef}: Cierre real vs cierre predicho (SARIMAX)",
        xaxis_title="Periodo",
        yaxis_title="Transacciones",
        template="plotly_white",
        width=1000,
        height=500
    )
    fig.show()

    tabla = subset[["periodo", "corte21", "cierre_mes", "cierre_hat", "diferencia", "diff_hat"]].copy()
    tabla["error_diff"] = tabla["diferencia"] - tabla["diff_hat"]
    tabla["error_cierre"] = tabla["cierre_mes"] - tabla["cierre_hat"]

    print(f"\n📊 Comparación real vs predicho – Entidad {cod_ef}")
    print(tabla.to_string(index=False))


# ============================
# 🔹 Escritura al grafo
# ============================

Q_WRITE_PRED = """
MATCH (e:Entidad {codEF:$cod_ef})
MATCH (p:Periodo {id:$periodo})
MERGE (pr:PrediccionDiferenciaSARIMA {codEF:$cod_ef, periodo:$periodo})
SET pr.corte21        = $corte21,
    pr.cierre_real    = $cierre_real,
    pr.cierre_hat     = $cierre_hat,
    pr.diff_real      = $diff_real,
    pr.diff_hat       = $diff_hat,
    pr.ts             = datetime()
MERGE (e)-[:TIENE_PREDICCION_SARIMA]->(pr)
MERGE (pr)-[:PARA_PERIODO]->(p)
"""

def escribir_predicciones_en_grafo(df_pred):
    escritos = 0
    with driver.session(database="achdb") as s:
        for row in df_pred.itertuples(index=False):
            if pd.isna(row.diff_hat) or pd.isna(row.cierre_hat):
                continue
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
            escritos += 1
    print(f"✅ Predicciones SARIMA escritas en el grafo. Filas escritas: {escritos}")


# ============================
# 🔹 MAIN
# ============================

if __name__ == "__main__":
    df = build_dataset()
    df_pred, mae, rmse, r2 = train_sarima(df)

    for e in ["2101", "2104", "2106"]:
        comparar_entidad(df_pred, e)

    escribir_predicciones_en_grafo(df_pred)
