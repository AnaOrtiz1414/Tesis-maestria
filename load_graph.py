# load_graph.py
# ---------------------------------------------
# Carga dos fuentes de datos (cierre mensual y corte 21),
# normaliza las fechas, identifica si un registro es corte_21 o cierre,
# construye el grafo en Neo4j (Entidad–Transaccion–Servicio–Estado–Periodo)
# y marca cada transacción con flags es_corte21 / es_cierre.
# ---------------------------------------------

import os
import hashlib
import calendar
from datetime import datetime

import pandas as pd
from tqdm import tqdm
from neo4j import GraphDatabase
from dotenv import load_dotenv
import chardet

# ============================
# 🔹 RUTAS DE ARCHIVOS (AJUSTA SI CAMBIAN)
# ============================

# Carpeta base del proyecto
BASE_DIR = "/Users/anaortiz/Documents/Universidad Central/Proyecto de grado/data"

# Archivo CSV con el acumulado mensual (cierre de mes)
CSV_CIERRE_PATH = os.path.join(BASE_DIR, "COMPILADO.csv")

# Archivo Excel con el corte al día 21 de cada mes
XLSX_21_PATH = os.path.join(BASE_DIR, "consolidado_prefactura 01-21.xlsx")

# ============================
# 🔹 Conexión Neo4j
# ============================

# Carga variables de entorno desde .env (URI, USER, PASSWORD)
load_dotenv()
URI = os.getenv("NEO4J_URI")
USER = os.getenv("NEO4J_USER")
PASSWORD = os.getenv("NEO4J_PASSWORD")

# Driver de conexión a la base "achdb"
driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD), database="achdb")

# ============================
# 🔹 Constraints
# ============================

# Constraints para asegurar unicidad de nodos clave
CONSTRAINTS = [
    "CREATE CONSTRAINT ent_unique IF NOT EXISTS FOR (e:Entidad) REQUIRE e.codEF IS UNIQUE",
    "CREATE CONSTRAINT srv_unique IF NOT EXISTS FOR (s:Servicio) REQUIRE s.nombre IS UNIQUE",
    "CREATE CONSTRAINT est_unique IF NOT EXISTS FOR (st:Estado) REQUIRE st.tipo IS UNIQUE",
    "CREATE CONSTRAINT per_unique IF NOT EXISTS FOR (p:Periodo) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT tx_unique IF NOT EXISTS FOR (t:Transaccion) REQUIRE t.uid IS UNIQUE",
]

# ============================
# 🔹 Cypher de upsert
# ============================

# UPSERT_CYPHER:
#  - Crea/actualiza Entidad, Servicio, Estado, Periodo y Transaccion
#  - Marca cada Transaccion con:
#      cantidad, fecha_fin, es_corte21 (True/False), es_cierre (True/False)
#  - Crea relaciones REALIZA, DE_SERVICIO, TIENE_ESTADO, EN_PERIODO
UPSERT_CYPHER = """
UNWIND $rows AS row
MERGE (e:Entidad {codEF: row.cod_ef})
  ON CREATE SET e.nombre = row.nombre_ef
  ON MATCH  SET e.nombre = coalesce(e.nombre, row.nombre_ef)

MERGE (s:Servicio {nombre: row.origen})
MERGE (st:Estado {tipo: row.estado})

MERGE (p:Periodo {id: row.periodo_id})
  ON CREATE SET p.anio = toInteger(row.anio),
                p.mes  = toInteger(row.mes)

MERGE (t:Transaccion {uid: row.uid})
  ON CREATE SET
      t.cantidad   = toInteger(row.cantidad),
      t.fecha_fin  = date(row.fecha_fin),
      t.es_corte21 = row.es_corte21,
      t.es_cierre  = row.es_cierre
  ON MATCH SET
      t.cantidad   = toInteger(row.cantidad),
      t.fecha_fin  = date(row.fecha_fin),
      t.es_corte21 = row.es_corte21,
      t.es_cierre  = row.es_cierre

MERGE (e)-[:REALIZA]->(t)
MERGE (t)-[:DE_SERVICIO]->(s)
MERGE (t)-[:TIENE_ESTADO]->(st)
MERGE (t)-[:EN_PERIODO]->(p)
"""

# ============================
# 🔹 Utilidades
# ============================

def detect_encoding(file_path, n_bytes=10000):
    """
    Detecta el encoding del archivo (útil para el CSV grande)
    usando chardet para evitar errores de lectura.
    """
    with open(file_path, "rb") as f:
        raw = f.read(n_bytes)
    result = chardet.detect(raw)
    return result["encoding"]

def ensure_constraints():
    """
    Crea los constraints necesarios en Neo4j solo si no existen.
    """
    with driver.session(database="achdb") as session:
        for stmt in CONSTRAINTS:
            session.run(stmt)

def clean_str(x):
    """
    Convierte a string, hace strip y deja None si viene NaN.
    """
    return None if pd.isna(x) else str(x).strip()

def normalize_date(dstr):
    """Convierte fechas a formato YYYY-MM-DD usando FECHA_FIN."""
    if not dstr:
        return None
    dstr = dstr.strip()

    # 👉 Si viene con hora tipo '2025-10-21 00:00:00', me quedo solo con la parte de fecha
    if " " in dstr:
        dstr = dstr.split(" ")[0]

    try:
        if "/" in dstr:  # DD/MM/YYYY
            return datetime.strptime(dstr, "%d/%m/%Y").strftime("%Y-%m-%d")
        if "-" in dstr:  # YYYY-MM-DD
            return datetime.strptime(dstr, "%Y-%m-%d").strftime("%Y-%m-%d")
    except Exception:
        print(f"⚠️ Fecha inválida detectada: {dstr}")
        return None
    return None


def y_m_from_date(dstr):
    """
    A partir de una fecha YYYY-MM-DD devuelve:
      - año (int)
      - mes  (int)
      - periodo_id en formato 'YYYY-MM'
    """
    y = int(dstr[0:4])
    m = int(dstr[5:7])
    return y, m, f"{y:04d}-{m:02d}"

def row_uid(cod_ef, origen, estado, fecha_fin, cantidad, es_corte21, es_cierre):
    """
    Genera un UID estable para cada transacción combinando:
    entidad, servicio, estado, fecha_fin, cantidad y tipo de corte.
    Así evitamos duplicados en Neo4j.
    """
    base = f"{cod_ef}|{origen}|{estado}|{fecha_fin}|{cantidad}|{int(es_corte21)}|{int(es_cierre)}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()

def dataframe_to_rows(df):
    """
    Convierte un DataFrame ya renombrado en una lista de dicts
    con las claves que espera el UPSERT_CYPHER.
    También:
      - filtra registros sin campos mínimos
      - filtra años < 2024
      - marca es_corte21 / es_cierre según día de la fecha_fin
    """
    rows = []
    for _, r in df.iterrows():
        cod_ef    = clean_str(r.get("cod_ef"))
        nombre_ef = clean_str(r.get("nombre_ef"))
        origen    = clean_str(r.get("origen"))
        estado    = clean_str(r.get("estado"))
        fecha_fin = normalize_date(clean_str(r.get("fecha_fin")))
        cantidad  = int(r.get("cantidad") or 0)

        # Validación mínima: si algo esencial falta, se descarta la fila
        if not (cod_ef and origen and estado and fecha_fin):
            continue

        # Solo usamos años >= 2024 (se excluye 2023 y anteriores)
        if fecha_fin < "2024-01-01":
            continue

        # Año, mes y periodo_id (YYYY-MM)
        anio, mes, periodo_id = y_m_from_date(fecha_fin)

        # Día de la fecha fin, y total de días del mes (para saber si es cierre)
        day = int(fecha_fin[8:10])
        days_in_month = calendar.monthrange(anio, mes)[1]

        # Flags de tipo de corte
        es_corte21 = (day == 21)
        es_cierre  = (day == days_in_month)

        # UID único por combinación entidad–servicio–estado–fecha–tipo_corte
        uid = row_uid(cod_ef, origen, estado, fecha_fin, cantidad, es_corte21, es_cierre)

        rows.append({
            "cod_ef": cod_ef,
            "nombre_ef": nombre_ef,
            "origen": origen,
            "estado": estado,
            "fecha_fin": fecha_fin,
            "cantidad": cantidad,
            "anio": anio,
            "mes": mes,
            "periodo_id": periodo_id,
            "es_corte21": es_corte21,
            "es_cierre": es_cierre,
            "uid": uid
        })
    return rows

def batch(iterable, n=1000):
    """
    Generador que parte una lista en chunks de tamaño n,
    para enviar a Neo4j en lotes y no reventar la memoria.
    """
    l = len(iterable)
    for i in range(0, l, n):
        yield iterable[i:i+n]

# ============================
# 🔹 Carga de la base mensual (COMPILADO.csv)
# ============================

def load_cierre():
    """
    Lee el archivo COMPILADO.csv (cierre mensual),
    normaliza columnas y lo convierte en filas listas para Neo4j.
    """
    print("=== Cargando base mensual (COMPILADO.csv) ===")
    encoding = detect_encoding(CSV_CIERRE_PATH)
    print(f"📂 Encoding detectado: {encoding}")

    # Lectura del CSV original
    df = pd.read_csv(
        CSV_CIERRE_PATH,
        sep=";",
        dtype=str,
        keep_default_na=False,
        encoding=encoding
    ).replace({"": None})

    # Mapa de nombres originales → nombres internos
    COLUMN_MAP = {
        "Cod. EF": "cod_ef",
        "Nombre EF": "nombre_ef",
        "Origen": "origen",
        "Estado": "estado",
        "Registros": "cantidad",
        "FECHA_FIN": "fecha_fin"
    }
    df = df.rename(columns=COLUMN_MAP)

    print("🔎 Columnas (mensual) después de renombrar:", df.columns.tolist())
    print(df.head())

    # Aseguramos que 'cantidad' sea numérico
    if "cantidad" in df.columns:
        df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce").fillna(0).astype(int)

    # Transformamos a lista de dicts lista para UPSERT_CYPHER
    rows = dataframe_to_rows(df)
    print(f"📊 Filas procesadas (mensual): {len(rows)}")
    return rows

# ============================
# 🔹 Carga base corte 21 (Excel)
# ============================

def load_corte21():
    """
    Lee el archivo Excel con el corte al día 21,
    normaliza columnas y lo convierte en filas listas para Neo4j.
    """
    print("=== Cargando base corte 21 (Excel) ===")
    df = pd.read_excel(
        XLSX_21_PATH,
        dtype=str
    ).replace({"": None})

    # Mapa de columnas similar al del CSV
    COLUMN_MAP_21 = {
        "Cod. EF": "cod_ef",
        "Nombre EF": "nombre_ef",
        "Origen": "origen",
        "Estado": "estado",
        "Registros": "cantidad",
        "FECHA_FIN": "fecha_fin"
    }
    df = df.rename(columns=COLUMN_MAP_21)

    print("🔎 Columnas (corte21) después de renombrar:", df.columns.tolist())
    print(df.head())

    if "cantidad" in df.columns:
        df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce").fillna(0).astype(int)

    rows = dataframe_to_rows(df)
    print(f"📊 Filas procesadas (corte21): {len(rows)}")
    return rows

# ============================
# 🔹 MAIN
# ============================

def main():
    """
    Punto de entrada:
      1) Crea constraints
      2) Carga cierre mensual
      3) Carga corte 21
      4) Une filas y las envía a Neo4j en lotes.
    """
    ensure_constraints()

    rows_cierre = load_cierre()
    rows_21 = load_corte21()

    # Unimos las filas de las dos fuentes
    all_rows = rows_cierre + rows_21
    print(f"📊 Total filas a cargar en Neo4j: {len(all_rows)}")

    if not all_rows:
        print("⚠️ No hay filas para cargar. Revisa las columnas y las fechas.")
        return

    # Carga en lotes a Neo4j
    with driver.session(database="achdb") as session:
        for chunk in tqdm(list(batch(all_rows, n=2000)), desc="Cargando a Neo4j"):
            session.run(UPSERT_CYPHER, rows=chunk)

    print("✅ Carga completada.")

if __name__ == "__main__":
    main()
