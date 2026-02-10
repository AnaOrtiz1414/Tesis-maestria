# reset_achdb.py
import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

# ============================
# 🔹 Cargar credenciales desde .env
# ============================
load_dotenv()
URI = os.getenv("NEO4J_URI")
USER = os.getenv("NEO4J_USER")
PASSWORD = os.getenv("NEO4J_PASSWORD")

if not URI or not USER or not PASSWORD:
    raise ValueError("❌ Faltan NEO4J_URI, NEO4J_USER o NEO4J_PASSWORD en el .env")

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD), database="achdb")

# ============================
# 🔹 Funciones de limpieza
# ============================

def drop_constraints(session):
    print("\n🧹 Eliminando constraints...")
    result = session.run("SHOW CONSTRAINTS YIELD name RETURN name")
    names = [r["name"] for r in result]
    if not names:
        print("  - No hay constraints definidos.")
        return
    for name in names:
        print(f"  - DROP CONSTRAINT {name}")
        session.run(f"DROP CONSTRAINT {name} IF EXISTS")
    print("✅ Constraints eliminados.")

def drop_indexes(session):
    print("\n🧹 Eliminando índices (excepto LOOKUP internos)...")
    result = session.run("SHOW INDEXES YIELD name, type RETURN name, type")
    dropped_any = False
    for r in result:
        name = r["name"]
        idx_type = r["type"]
        # No tocar los LOOKUP que usa Neo4j internamente
        if idx_type == "LOOKUP":
            continue
        print(f"  - DROP INDEX {name} (tipo {idx_type})")
        session.run(f"DROP INDEX {name} IF EXISTS")
        dropped_any = True
    if not dropped_any:
        print("  - No había índices (o solo LOOKUP).")
    else:
        print("✅ Índices eliminados.")

def delete_all_data(session):
    print("\n🧨 Borrando TODOS los nodos y relaciones de la base achdb...")
    # Usamos un borrado por lotes por si hay muchos nodos
    result = session.run("MATCH (n) RETURN count(n) AS total")
    total = result.single()["total"]
    print(f"  - Nodos detectados: {total}")
    if total == 0:
        print("  - No había datos para borrar.")
        return

    # Borrado en chunks para bases grandes
    while True:
        res = session.run("""
            MATCH (n)
            WITH n LIMIT 10000
            DETACH DELETE n
            RETURN count(*) AS borrados
        """)
        borrados = res.single()["borrados"]
        if borrados == 0:
            break
        print(f"  - Borrados {borrados} nodos en este lote...")
    print("✅ Datos borrados (nodos y relaciones).")

# ============================
# 🔹 MAIN
# ============================

def main():
    print("======================================")
    print("   🚨 RESET COMPLETO DE LA BASE achdb")
    print("   Esto eliminará datos, índices y constraints.")
    print("======================================")

    confirm = input("¿Estás segura? Escribe 'SI' para continuar: ")
    if confirm.strip().upper() != "SI":
        print("❎ Operación cancelada.")
        return

    with driver.session(database="achdb") as session:
        # 1) Borrar datos
        delete_all_data(session)
        # 2) Borrar constraints
        drop_constraints(session)
        # 3) Borrar índices
        drop_indexes(session)

    print("\n🎯 La base achdb quedó limpia. Ya puedes volver a correr load_graph.py desde cero.")

if __name__ == "__main__":
    main()
