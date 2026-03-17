import pandas as pd
import numpy as np

df = pd.read_csv(r'Data\tsort_con_audio_features.csv')

# 2. Definir las columnas que queremos imputar
features = ['valence', 'energy', 'tempo', 'danceability', 'mode', 'acousticness', 'loudness']

print(f"Buscando huecos en las columnas: {features}")


# Agrupamos por año y rellenamos los nulos con la media de ese mismo año
for feature in features:
    # Calculamos la media por año para esa característica
    df[feature] = df[feature].fillna(df.groupby('year')[feature].transform('mean'))

# Si algún año no tenía ninguna canción con datos rellenamos con la media global
for feature in features:
    if df[feature].isnull().any():
        global_mean = df[feature].mean()
        df[feature] = df[feature].fillna(global_mean)
        print(f"Se usó media global para algunos registros en: {feature}")

# Como 'mode' es binario (0 o 1), el promedio da decimaleslo redondeamos para que vuelva a ser 0 o 1.
df['mode'] = df['mode'].round().astype(float)

# Verificación
nulos_finales = df[features].isnull().sum().sum()
print("-" * 30)
if nulos_finales == 0:
    print("¡Éxito! Ya no quedan valores nulos en las audio features.")
else:
    print(f"Aún quedan {nulos_finales} valores nulos.")

# 7. Guardar el dataset definitivo 
df.to_csv('tsort_final_imputado.csv', index=False)
print("Archivo final guardado como: tsort_final_imputado.csv")