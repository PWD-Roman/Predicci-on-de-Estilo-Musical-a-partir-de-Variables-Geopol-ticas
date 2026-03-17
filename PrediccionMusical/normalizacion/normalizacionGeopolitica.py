import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# =========================
# 1. CARGAR DATASET (sin warning)
# =========================
df = pd.read_csv(
    r"Data\V-Dem-CY-FullOthers-v16_csv\V-Dem-CY-Full+Others-v16.csv",
    low_memory=False
)

# =========================
# 2. SELECCIONAR COLUMNAS NECESARIAS
# =========================
cols = [
    "country_name",
    "year",
    "v2x_polyarchy",
    "v2x_libdem",
    "v2x_partipdem",
    "v2x_delibdem",
    "v2x_egaldem",
    "v2xel_frefair"
]

df = df[cols].copy()

# =========================
# 3. FILTRAR PERIODO (1920 - 2015)
# =========================
df = df[(df["year"] >= 1920) & (df["year"] <= 2015)]

# =========================
# 4. ELIMINAR NULOS IMPORTANTES
# =========================
df = df.dropna(subset=[
    "v2x_polyarchy",
    "v2x_libdem",
    "v2x_partipdem",
    "v2x_delibdem",
    "v2x_egaldem",
    "v2xel_frefair"
])

# =========================
# 5. CREAR VARIABLES (X)
# =========================
df["STABILITY_INDEX"] = (
    df["v2x_libdem"] +
    df["v2x_polyarchy"] +
    df["v2xel_frefair"]
) / 3

df["TENSION_INDEX"] = (
    (1 - df["v2x_delibdem"]) +
    (1 - df["v2x_egaldem"])
) / 2

df["INEQUALITY_INDEX"] = 1 - df["v2x_egaldem"]

df["SOCIAL_PARTICIPATION"] = df["v2x_partipdem"]

# Cambio político (dinámica temporal)
df = df.sort_values(["country_name", "year"])
df["POLITICAL_CHANGE"] = df.groupby("country_name")["v2x_polyarchy"].diff().abs()

# Rellenar NaN del primer año por país
df["POLITICAL_CHANGE"] = df["POLITICAL_CHANGE"].fillna(0)

# =========================
# 6. CONVERTIR A LUSTROS
# =========================
df["lustro"] = (df["year"] // 5) * 5

# =========================
# 7. MAPEAR REGIONES
# =========================
usa = ["United States"]
eng = ["United Kingdom"]

europa = [
    "France", "Germany", "Italy", "Spain", "Netherlands",
    "Belgium", "Sweden", "Norway", "Denmark", "Finland",
    "Switzerland", "Austria", "Ireland", "Portugal",
    "Poland", "Czech Republic", "Hungary", "Greece"
]

def map_region(country):
    if country in usa:
        return "usa"
    elif country in eng:
        return "eng"
    elif country in europa:
        return "eur"
    else:
        return "row"

df["region"] = df["country_name"].apply(map_region)

# =========================
# 8. AGRUPAR POR LUSTRO Y REGIÓN
# =========================
df_grouped = df.groupby(["lustro", "region"]).agg({
    "STABILITY_INDEX": "mean",
    "TENSION_INDEX": "mean",
    "INEQUALITY_INDEX": "mean",
    "SOCIAL_PARTICIPATION": "mean",
    "POLITICAL_CHANGE": "mean"
}).reset_index()

# =========================
# 9. NORMALIZAR VARIABLES (0-1)
# =========================
scaler = MinMaxScaler()

cols_to_scale = [
    "STABILITY_INDEX",
    "TENSION_INDEX",
    "INEQUALITY_INDEX",
    "SOCIAL_PARTICIPATION",
    "POLITICAL_CHANGE"
]

df_grouped[cols_to_scale] = scaler.fit_transform(df_grouped[cols_to_scale])

# =========================
# 10. EXPORTAR DATASET FINAL
# =========================
df_grouped.to_csv("dataset_geopolitico_lustros_1920_2015.csv", index=False)

# =========================
# 11. VERIFICACIÓN
# =========================
print("✅ Dataset geopolitico listo:")
print(df_grouped.head())

print("\n📊 Estadísticas:")
print(df_grouped.describe())