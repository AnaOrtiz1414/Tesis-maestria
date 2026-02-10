# 02_load_delta_mensual_neo4j.py
# ---------------------------------------------------------
# Carga delta_mensual_limpia.csv a Neo4j en nodos mensuales:
# (Entidad)-[:TIENE_DELTA_MENSUAL]->(DeltaMensual)-[:PARA_PERIODO]->(Periodo)
# ---------------------------------------------------------

import os
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_DELTA = os.path.join(DATA_DIR, "delta_mensual_limpia.csv")

load_dotenv()
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")),
    database="achdb"
)

CONSTRAINTS = [
    "CREATE CONSTRAINT ent_unique IF NOT EXISTS FOR (e:Entidad) REQUIRE e.codEF IS UNIQUE",
    "CREATE CONSTRAINT per_unique IF NOT EXISTS FOR (p:Periodo) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT delta_unique IF NOT EXISTS FOR (d:DeltaMensual) REQUIRE d.uid IS UNIQUE",
]

UPSERT = """
UNWIND $rows AS row

MERGE (e:Entidad {codEF: row.cod_ef})

MERGE (p:Periodo {id: row.periodo})
  ON CREATE SET p.anio = toInteger(row.anio),
                p.mes  = toInteger(row.mes)

MERGE (d:DeltaMensual {uid: row.uid})
SET d.codEF               = row.cod_ef,
    d.periodo             = row.periodo,
    d.corte21             = toFloat(row.corte21),
    d.cierre_mes          = toFloat(row.cierre_mes),
    d.diferencia          = toFloat(row.diferencia),
    d.pct_dif_vs_corte21  = CASE
                              WHEN row.pct_dif_vs_corte21 IS NULL THEN NULL
                              ELSE toFloat(row.pct_dif_vs_corte21)
                            END,
    d.ts                  = datetime()

MERGE (e)-[:TIENE_DELTA_MENSUAL]->(d)
MERGE (d)-[:PARA_PERIODO]->(p)
"""

def ensure_constraints():
    with driver.session(database="achdb") as s:
        for stmt in CONSTRAINTS:
            s.run(stmt)

def chunker(lst, n=2000):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def main():
    if not os.path.exists(CSV_DELTA):
        raise FileNotFoundError(f"No existe {CSV_DELTA}. Primero corre: python 01_build_tabla_delta_mensual.py")

    df = pd.read_csv(CSV_DELTA, dtype=str).replace({"": None})

    # casting seguro
    for c in ["corte21", "cierre_mes", "diferencia", "pct_dif_vs_corte21"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # uid estable: cod_ef|periodo (suficiente para unicidad mensual)
    df["uid"] = df["cod_ef"].astype(str) + "|" + df["periodo"].astype(str)

    rows = df.to_dict(orient="records")
    if not rows:
        raise ValueError("delta_mensual_limpia.csv está vacío.")

    ensure_constraints()

    with driver.session(database="achdb") as s:
        for chunk in tqdm(list(chunker(rows, n=2000)), desc="Cargando DeltaMensual a Neo4j"):
            s.run(UPSERT, rows=chunk)

    print("✅ Carga a Neo4j completada: DeltaMensual")

if __name__ == "__main__":
    main()
