# train_predict_diff.py
# ---------------------------------------------
# 1) Lee del grafo los acumulados de transacciones al corte 21 y al cierre
# 2) Calcula la diferencia (cierre - corte21) por entidad y periodo
# 3) Construye features temporales (año, mes, lags, rolling)
# 4) Entrena un LightGBM para predecir esa diferencia
# 5) Reconstruye la predicción del cierre: cierre_hat = corte21 + diff_hat
# 6) Genera gráficos y tablas real vs predicho por entidad
# 7) (Opcional) Escribe las predicciones de vuelta al grafo.
# ---------------------------------------------

import os
from math import sqrt

import pandas as pd
import plotly.graph_objects as go  # 🔹 gráfico interactivo
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor  # 🔹 usamos LightGBM en lugar de XGBoost

# ============================
# 🔹 Conexión Neo4j
# ============================

# Carga credenciales desde .env
load_dotenv()
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")),
    database="achdb"
)

def run_df(query, params=None):
    """
    Ejecuta un query Cypher y devuelve el resultado como DataFrame.
    """
    with driver.session() as s:
        return pd.DataFrame(s.run(query, params or {}).data())

# ============================
# 🔹 Queries: corte21 y cierre mensual
# ============================

# Agrega por entidad y periodo la suma de cantidad solo para transacciones marcadas como es_corte21 = true
Q_CORTE21 = """
MATCH (e:Entidad)-[:REALIZA]->(t:Transaccion {es_corte21:true})-[:EN_PERIODO]->(p:Periodo)
RETURN p.id AS periodo,
       e.codEF AS cod_ef,
       SUM(t.cantidad) AS corte21
"""

# Agrega por entidad y periodo la suma de cantidad solo para transacciones marcadas como es_cierre = true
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

    # Aseguramos tipos numéricos
    corte21["corte21"] = pd.to_numeric(corte21["corte21"], errors="coerce")
    cierre["cierre_mes"] = pd.to_numeric(cierre["cierre_mes"], errors="coerce")

    # Inner join: solo periodos/entidades que tienen ambos cortes
    df = corte21.merge(cierre, on=["cod_ef", "periodo"], how="inner")
    df = df.dropna(subset=["corte21", "cierre_mes"])

    # Diferencia entre cierre mensual y corte al día 21
    df["diferencia"] = df["cierre_mes"] - df["corte21"]

    # Ordenamos por entidad y periodo para que los lags tengan sentido
    df = df.sort_values(["cod_ef", "periodo"])

    # Extraemos año y mes del periodo 'YYYY-MM'
    df["anio"] = df["periodo"].str.slice(0, 4).astype(int)
    df["mes"] = df["periodo"].str.slice(5, 7).astype(int)

    # Lag 1 de la diferencia (diferencia del periodo anterior por entidad)
    df["diff_lag1"] = df.groupby("cod_ef")["diferencia"].shift(1)

    # Media móvil de 3 meses de la diferencia, desplazada 1 mes para evitar fuga de info
    df["diff_roll3"] = (
        df.groupby("cod_ef")["diferencia"]
          .shift(1)
          .rolling(3)
          .mean()
    )

    # Eliminamos filas donde aún no se pueden calcular lags/rolling
    df = df.dropna(subset=["diff_lag1", "diff_roll3"])

    return df

# ============================
# 🔹 Entrenamiento y validación temporal
# ============================

def train_model(df):
    """
    Entrena un modelo LightGBM para predecir la diferencia (cierre - corte21).
    Usa validación temporal (TimeSeriesSplit) para evaluar estabilidad.
    Devuelve:
      - modelo final entrenado con todo el histórico
      - df con columnas diff_hat y cierre_hat
      - lista de features usadas.
    """
    # Features de entrada: nivel actual de corte21 + info temporal y dinámica de la diferencia
    features = ["corte21", "anio", "mes", "diff_lag1", "diff_roll3"]

    # Matriz X (features) y vector y (target = diferencia)
    X = df[features].copy()
    y = df["diferencia"].copy()

    tscv = TimeSeriesSplit(n_splits=3)
    print("=== Validación temporal (TimeSeriesSplit) sobre la diferencia cierre−corte21 ===")
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        # Split respetando el orden temporal
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Modelo LightGBM para regresión
        model = LGBMRegressor(
            n_estimators=700,
            max_depth=-1,          # -1 = sin límite explícito de profundidad
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="regression",
            random_state=7
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)

        # Métricas por fold
        mae = mean_absolute_error(y_val, y_pred)
        rmse = sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)

        print(f"Fold {fold+1} → MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.2f}")

    # Entrenamos modelo final con todo el histórico disponible
    final_model = LGBMRegressor(
        n_estimators=700,
        max_depth=-1,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="regression",
        random_state=7
    )
    final_model.fit(X, y)

    # Copiamos df para no pisar el original
    df = df.copy()

    # diff_hat: predicción de la diferencia cierre - corte21
    df["diff_hat"] = final_model.predict(X)

    # cierre_hat: reconstrucción del cierre mensual previsto
    df["cierre_hat"] = df["corte21"] + df["diff_hat"]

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

    # 🔹 Gráfico interactivo con Plotly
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

    # Tabla detalle
    tabla = subset[[
        "periodo",
        "corte21",
        "cierre_mes",
        "cierre_hat",
        "diferencia",
        "diff_hat"
    ]].copy()
    tabla["error_diff"] = tabla["diferencia"] - tabla["diff_hat"]
    tabla["error_cierre"] = tabla["cierre_mes"] - tabla["cierre_hat"]

    print(f"\n📊 Comparación real vs predicho – Entidad {cod_ef}")
    print(tabla.to_string(index=False))

# ============================
# 🔹 Escribir predicciones al grafo (opcional)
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
