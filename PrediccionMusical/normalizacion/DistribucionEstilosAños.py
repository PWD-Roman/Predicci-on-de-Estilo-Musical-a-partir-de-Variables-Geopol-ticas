# ==========================================
# DATASET (LUSTRO, REGION) → ESTILOS
# ==========================================

import pandas as pd

print("Cargando dataset...")

df = pd.read_csv(r"Data\dataset_con_clusters.csv")

# ==========================================
# 1. LIMPIAR YEAR
# ==========================================

df["year"] = df["year"].astype(int)

# crear lustros
df["lustro"] = (df["year"] // 5) * 5


# ==========================================
# 2. CONVERTIR A FORMATO LARGO (REGIONES)
# ==========================================

print("Transformando a formato (region)...")

geo_cols = ["raw_usa", "raw_eng", "raw_eur", "raw_row"]

df_long = df.melt(
    id_vars=["lustro", "estilo"],
    value_vars=geo_cols,
    var_name="region",
    value_name="peso"
)

# limpiar nombres de región
df_long["region"] = df_long["region"].str.replace("raw_", "")


# ==========================================
# 3. ELIMINAR PESOS CERO
# ==========================================

df_long = df_long[df_long["peso"] > 0]


# ==========================================
# 4. FILTRAR LUSTROS CON POCOS DATOS
# ==========================================

MIN_PESO = 50  # mínimo peso total por (lustro, region)

peso_total = df_long.groupby(["lustro", "region"])["peso"].sum()

validos = peso_total[peso_total >= MIN_PESO].index

df_long = df_long.set_index(["lustro", "region"])
df_long = df_long.loc[validos].reset_index()


# ==========================================
# 5. DISTRIBUCION DE ESTILOS POR (LUSTRO, REGION)
# ==========================================

print("Calculando distribuciones...")

tabla = pd.pivot_table(
    df_long,
    index=["lustro", "region"],
    columns="estilo",
    values="peso",
    aggfunc="sum",
    fill_value=0
)

# convertir a proporciones
tabla = tabla.div(tabla.sum(axis=1), axis=0)


# ==========================================
# 6. PESO TOTAL (IMPORTANTE)
# ==========================================

peso_total = df_long.groupby(["lustro", "region"])["peso"].sum()

tabla["peso_total"] = peso_total


# ==========================================
# 7. ORDENAR Y GUARDAR
# ==========================================

tabla = tabla.sort_index()

tabla.to_csv("dataset_lustro_region.csv")

print("\nDataset generado: dataset_lustro_region.csv")

print("\nPreview:")
print(tabla.head())