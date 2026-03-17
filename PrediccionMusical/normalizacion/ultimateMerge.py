import pandas as pd

# =========================
# 1. CARGAR DATASETS
# =========================
df_musica = pd.read_csv(r"Data\dataset_lustro_region.csv")
df_geo = pd.read_csv(r"Data\V-Dem-CY-FullOthers-v16_csv\dataset_geopolitico_lustros_1920_2015.csv")

# =========================
# 2. VERIFICAR COLUMNAS CLAVE
# =========================
print("Musica:", df_musica.columns)
print("Geo:", df_geo.columns)

# Asegurar tipos correctos
df_musica["lustro"] = df_musica["lustro"].astype(int)
df_geo["lustro"] = df_geo["lustro"].astype(int)

df_musica["region"] = df_musica["region"].str.lower()
df_geo["region"] = df_geo["region"].str.lower()

# =========================
# 3. FILTRAR SOLO LUSTROS COMUNES
# =========================
lustros_comunes = set(df_musica["lustro"]).intersection(set(df_geo["lustro"]))

df_musica = df_musica[df_musica["lustro"].isin(lustros_comunes)]
df_geo = df_geo[df_geo["lustro"].isin(lustros_comunes)]

# =========================
# 4. MERGE
# =========================
df_final = pd.merge(
    df_musica,
    df_geo,
    on=["lustro", "region"],
    how="inner"
)

# =========================
# 5. VALIDACIÓN
# =========================
print("\n✅ Resultado del merge:")
print(df_final.head())

print("\n📊 Shape final:", df_final.shape)

# Ver valores nulos
print("\n❗ Valores nulos:")
print(df_final.isnull().sum())

# =========================
# 6. LIMPIEZA FINAL
# =========================
df_final = df_final.dropna()

# =========================
# 7. EXPORTAR
# =========================
df_final.to_csv("dataset_final_modelo.csv", index=False)

print("\n🚀 Dataset final listo para ML")