# 01_build_tabla_delta_mensual.py
# ---------------------------------------------------------
# Construye la "tabla delta mensual limpia" a partir de:
#  - COMPILADO.csv (cierre mensual 2023-2024)
#  - consolidado_prefactura 01-21.xlsx (corte al día 21, 2024-2025)
#
# Salida:
#  - data/delta_mensual_limpia.csv
#
# Nota clave:
#  - El merge final es INNER por (cod_ef, periodo).
#  - Si queda vacío, imprime diagnóstico (rangos, intersección) para corregir cobertura/formato.
# ---------------------------------------------------------

import os
import re
from typing import Optional

import pandas as pd

# -------------------------
# Rutas (relativas al script)
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CSV_CIERRE_PATH = os.path.join(DATA_DIR, "COMPILADO.csv")
XLSX_21_PATH = os.path.join(DATA_DIR, "consolidado_prefactura 01-21.xlsx")
OUT_PATH = os.path.join(DATA_DIR, "delta_mensual_limpia.csv")

# -------------------------
# Utilidades
# -------------------------
def _detect_encoding(path: str) -> str:
    """
    Detecta encoding del CSV de cierre (evita UnicodeDecodeError).
    Usa chardet si está instalado; si no, cae a latin-1.
    """
    try:
        import chardet  # type: ignore
        with open(path, "rb") as f:
            raw = f.read(200000)
        enc = chardet.detect(raw).get("encoding") or "latin-1"
        return enc
    except Exception:
        return "latin-1"


def _clean_cod_ef(x) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s == "":
        return None
    # elimina .0 típico cuando vienen numéricos leídos como float
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def _normalize_date_any(x) -> pd.Timestamp:
    """
    Normaliza fechas que pueden venir como:
      - datetime / Timestamp
      - 'YYYY-MM-DD'
      - 'DD/MM/YYYY'
      - 'YYYY-MM-DD HH:MM:SS'
    Devuelve pd.NaT si no se puede parsear.
    """
    if pd.isna(x):
        return pd.NaT

    # si ya es datetime-like
    if isinstance(x, (pd.Timestamp,)):
        return x

    s = str(x).strip()
    if s == "":
        return pd.NaT

    # quitar hora
    if " " in s:
        s = s.split(" ")[0]

    # intentar parseo robusto
    # dayfirst=True ayuda con formatos DD/MM/YYYY
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def _period_yyyy_mm(dt: pd.Timestamp) -> Optional[str]:
    if pd.isna(dt):
        return None
    return f"{dt.year:04d}-{dt.month:02d}"


def _to_int(x) -> int:
    try:
        if pd.isna(x):
            return 0
        # soporta "1.234" o "1,234" dependiendo de origen: dejamos solo dígitos y signo
        s = str(x)
        s = s.replace(".", "").replace(",", "")
        s = re.sub(r"[^\d\-]", "", s)
        if s in ("", "-"):
            return 0
        return int(s)
    except Exception:
        return 0


# -------------------------
# Lectura y limpieza: cierre
# -------------------------
def load_cierre_mensual() -> pd.DataFrame:
    enc = _detect_encoding(CSV_CIERRE_PATH)

    df = pd.read_csv(
        CSV_CIERRE_PATH,
        sep=";",
        dtype=str,
        encoding=enc,
        keep_default_na=False,
    ).replace({"": None})

    # Normaliza nombres esperados
    col_map = {
        "Cod. EF": "cod_ef",
        "Nombre EF": "nombre_ef",
        "Origen": "origen",
        "Estado": "estado",
        "Registros": "cantidad",
        "FECHA_FIN": "fecha_fin",
    }
    df = df.rename(columns=col_map)

    needed = {"cod_ef", "fecha_fin", "cantidad"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"COMPILADO.csv no trae columnas esperadas: faltan {sorted(list(missing))}")

    df["cod_ef"] = df["cod_ef"].apply(_clean_cod_ef)
    df["fecha_dt"] = df["fecha_fin"].apply(_normalize_date_any)
    df["periodo"] = df["fecha_dt"].apply(_period_yyyy_mm)
    df["cantidad"] = df["cantidad"].apply(_to_int)

    # filtra nulos mínimos
    df = df.dropna(subset=["cod_ef", "periodo"])

    # Agrega por entidad y periodo
    df_m = (
        df.groupby(["cod_ef", "periodo"], as_index=False)
          .agg(cierre_mes=("cantidad", "sum"))
    )

    # Asegura formato periodo
    df_m["periodo"] = (
        pd.to_datetime(df_m["periodo"] + "-01", errors="coerce")
          .dt.strftime("%Y-%m")
    )

    return df_m


# -------------------------
# Lectura y limpieza: corte 21
# -------------------------
def load_corte21_mensual() -> pd.DataFrame:
    df = pd.read_excel(XLSX_21_PATH, dtype=str).replace({"": None})

    col_map = {
        "Cod. EF": "cod_ef",
        "Nombre EF": "nombre_ef",
        "Origen": "origen",
        "Estado": "estado",
        "Registros": "cantidad",
        "FECHA_FIN": "fecha_fin",
    }
    df = df.rename(columns=col_map)

    needed = {"cod_ef", "fecha_fin", "cantidad"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Prefactura (xlsx) no trae columnas esperadas: faltan {sorted(list(missing))}")

    df["cod_ef"] = df["cod_ef"].apply(_clean_cod_ef)
    df["fecha_dt"] = df["fecha_fin"].apply(_normalize_date_any)
    df["periodo"] = df["fecha_dt"].apply(_period_yyyy_mm)
    df["cantidad"] = df["cantidad"].apply(_to_int)

    df = df.dropna(subset=["cod_ef", "periodo"])

    # Agrega por entidad y periodo
    df_m = (
        df.groupby(["cod_ef", "periodo"], as_index=False)
          .agg(corte21=("cantidad", "sum"))
    )

    # Asegura formato periodo
    df_m["periodo"] = (
        pd.to_datetime(df_m["periodo"] + "-01", errors="coerce")
          .dt.strftime("%Y-%m")
    )

    return df_m


# -------------------------
# Construcción tabla delta
# -------------------------
def build_delta_table(df_cierre_m: pd.DataFrame, df_corte21_m: pd.DataFrame) -> pd.DataFrame:
    # Normalización extra (por si acaso)
    df_cierre_m["cod_ef"] = df_cierre_m["cod_ef"].astype(str).str.strip()
    df_corte21_m["cod_ef"] = df_corte21_m["cod_ef"].astype(str).str.strip()

    df_cierre_m["periodo"] = df_cierre_m["periodo"].astype(str).str.strip()
    df_corte21_m["periodo"] = df_corte21_m["periodo"].astype(str).str.strip()

    # INNER join: solo pares (entidad, periodo) donde existen ambos
    df = df_corte21_m.merge(df_cierre_m, on=["cod_ef", "periodo"], how="inner")

    # delta transaccional
    df["delta"] = df["cierre_mes"] - df["corte21"]

    # columnas finales limpias
    df = df[["cod_ef", "periodo", "corte21", "cierre_mes", "delta"]].copy()

    # orden
    df = df.sort_values(["cod_ef", "periodo"]).reset_index(drop=True)
    return df


def print_intersection_debug(df_cierre_m: pd.DataFrame, df_corte21_m: pd.DataFrame) -> None:
    print("\n=== DEBUG INTERSECCIÓN ===")
    print("Cierre: filas =", len(df_cierre_m), "| periodos únicos =", df_cierre_m["periodo"].nunique(), "| entidades únicas =", df_cierre_m["cod_ef"].nunique())
    print("Corte21: filas =", len(df_corte21_m), "| periodos únicos =", df_corte21_m["periodo"].nunique(), "| entidades únicas =", df_corte21_m["cod_ef"].nunique())

    print("\nCierre - periodos (min/max):", df_cierre_m["periodo"].min(), df_cierre_m["periodo"].max())
    print("Corte21 - periodos (min/max):", df_corte21_m["periodo"].min(), df_corte21_m["periodo"].max())

    p_cierre = set(df_cierre_m["periodo"].dropna().unique())
    p_21 = set(df_corte21_m["periodo"].dropna().unique())
    inter = sorted(p_cierre.intersection(p_21))

    print("\nIntersección de periodos (conteo):", len(inter))
    print("Primeros 20 periodos en intersección:", inter[:20])

    if len(inter) > 0:
        df_c = df_cierre_m[df_cierre_m["periodo"].isin(inter)][["cod_ef", "periodo"]].drop_duplicates()
        df_2 = df_corte21_m[df_corte21_m["periodo"].isin(inter)][["cod_ef", "periodo"]].drop_duplicates()
        inter_pairs = df_c.merge(df_2, on=["cod_ef", "periodo"], how="inner")
        print("\nIntersección de pares (cod_ef, periodo) (conteo):", len(inter_pairs))
        print(inter_pairs.head(10).to_string(index=False))

    print("\nEjemplo periodos cierre (10):", sorted(list(p_cierre))[:10])
    print("Ejemplo periodos corte21 (10):", sorted(list(p_21))[:10])
    print("=== FIN DEBUG ===\n")


def main():
    if not os.path.exists(CSV_CIERRE_PATH):
        raise FileNotFoundError(f"No existe: {CSV_CIERRE_PATH}")
    if not os.path.exists(XLSX_21_PATH):
        raise FileNotFoundError(f"No existe: {XLSX_21_PATH}")

    print("Leyendo y limpiando CIERRE (COMPILADO.csv)...")
    df_cierre_m = load_cierre_mensual()

    print("Leyendo y limpiando CORTE21 (prefactura.xlsx)...")
    df_corte21_m = load_corte21_mensual()

    # Diagnóstico siempre (para que no trabajes a ciegas)
    print_intersection_debug(df_cierre_m, df_corte21_m)

    print("Construyendo tabla delta (INNER por cod_ef + periodo)...")
    df_delta = build_delta_table(df_cierre_m, df_corte21_m)

    if df_delta.empty:
        # además guarda los agregados para inspección rápida
        dbg1 = os.path.join(DATA_DIR, "_debug_cierre_m.csv")
        dbg2 = os.path.join(DATA_DIR, "_debug_corte21_m.csv")
        df_cierre_m.to_csv(dbg1, index=False, encoding="utf-8")
        df_corte21_m.to_csv(dbg2, index=False, encoding="utf-8")
        raise ValueError(
            "La tabla delta quedó vacía.\n"
            "Revisa el DEBUG de intersección arriba.\n"
            f"Te dejé agregados para inspección:\n- {dbg1}\n- {dbg2}"
        )

    df_delta.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"✅ Tabla delta limpia creada: {OUT_PATH}")
    print("\nMuestra (primeras 20 filas):")
    print(df_delta.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
