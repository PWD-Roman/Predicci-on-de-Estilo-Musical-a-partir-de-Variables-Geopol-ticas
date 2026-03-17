import pandas as pd
import re
import unicodedata
from rapidfuzz import process, fuzz

PATH_TSORT = r"Data\songs.csv"          
PATH_SPOTIFY = r"Data\spotify_data.csv"    
OUTPUT_SPOTIFY_CLEAN = r"Data\spotify_preparado.csv"
OUTPUT_FINAL = r"Data\tsort_con_audio_features.csv"


############ funcion para limpieza profunda del dataset ################
def normalize_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower().strip()

    text = unicodedata.normalize('NFKD', text).encode('ascii','ignore').decode()

    text = re.sub(r"^the\s+", "", text)

    text = re.sub(r"\(.*?\)", "", text)

    text = re.sub(r"feat\.?.*", "", text)
    text = re.sub(r"ft\.?.*", "", text)

    text = text.split("-")[0]

    text = re.split(r"&|,| and ", text)[0]

    text = re.sub(r"[^\w\s]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


############# Paso 1 (procesando el dataset de spotify) ####################

print("Procesando dataset Spotify...")

cols_spotify = [
    'artist_name', 'track_name', 'popularity',
    'valence', 'energy', 'tempo',
    'danceability', 'mode', 'acousticness', 'loudness'
]

df_sp = pd.read_csv(PATH_SPOTIFY, usecols=cols_spotify)

df_sp = df_sp.rename(columns={
    'artist_name': 'artist',
    'track_name': 'name'
})

df_sp['artist_match'] = df_sp['artist'].apply(normalize_text)
df_sp['name_match'] = df_sp['name'].apply(normalize_text)

df_sp = df_sp.sort_values('popularity', ascending=False)
df_sp = df_sp.drop_duplicates(subset=['artist_match','name_match'], keep='first')

df_sp.to_csv(OUTPUT_SPOTIFY_CLEAN, index=False)

print(f"Dataset Spotify limpio guardado en: {OUTPUT_SPOTIFY_CLEAN}")


#################### Paso 2 (procesando el dataset de tsort)####################

print("Procesando dataset TSORT...")

df_ts = pd.read_csv(PATH_TSORT)

df_ts['artist_match'] = df_ts['artist'].apply(normalize_text)
df_ts['name_match'] = df_ts['name'].apply(normalize_text)


################# Paso 3 (hacemos merge) ##################

print("Realizando merge exacto...")

df_sp_ready = pd.read_csv(OUTPUT_SPOTIFY_CLEAN)

columnas_finales = [
    'artist_match','name_match',
    'valence','energy','tempo',
    'danceability','mode','acousticness','loudness'
]

df_final = pd.merge(
    df_ts,
    df_sp_ready[columnas_finales],
    on=['artist_match','name_match'],
    how='left'
)


####################### Paso 4 (iniciamos anexion por similitud) ########################

print("Iniciando fuzzy matching por artista + canción...")

missing = df_final[df_final['valence'].isna()].copy()

spotify_by_artist = df_sp_ready.groupby('artist_match')

features = [
    'valence','energy','tempo',
    'danceability','mode','acousticness','loudness'
]

for idx, row in missing.iterrows():

    artist = normalize_text(row['artist'])
    song = normalize_text(row['name'])

    if artist not in spotify_by_artist.groups:
        continue

    subset = spotify_by_artist.get_group(artist)

    choices = subset['name_match'].tolist()

    result = process.extractOne(
        song,
        choices,
        scorer=fuzz.token_sort_ratio
    )

    if result and result[1] >= 90:

        matched_song = result[0]

        matched_row = subset[subset['name_match'] == matched_song].iloc[0]

        df_final.loc[idx, features] = matched_row[features]

print("Fuzzy artista+canción terminado")


####################### Paso 5 (segundo fuzzi de solo canciones) ########################

print("Iniciando fuzzy matching SOLO por canción (threshold 90)...")

missing = df_final[df_final['valence'].isna()].copy()

spotify_song_list = df_sp_ready['name_match'].tolist()

for idx, row in missing.iterrows():

    song = normalize_text(row['name'])

    result = process.extractOne(
        song,
        spotify_song_list,
        scorer=fuzz.token_sort_ratio
    )

    if result and result[1] >= 90:

        matched_song = result[0]

        matched_row = df_sp_ready[df_sp_ready['name_match'] == matched_song].iloc[0]

        df_final.loc[idx, features] = matched_row[features]

print("Fuzzy solo canción terminado")


####################### Paso 6 (threshold del 80%) ########################

print("Iniciando fuzzy matching relajado (threshold 80)...")

missing = df_final[df_final['valence'].isna()].copy()

for idx, row in missing.iterrows():

    song = normalize_text(row['name'])

    if len(song) < 5:
        continue

    result = process.extractOne(
        song,
        spotify_song_list,
        scorer=fuzz.token_sort_ratio
    )

    if result and result[1] >= 80:

        matched_song = result[0]

        matched_row = df_sp_ready[df_sp_ready['name_match'] == matched_song].iloc[0]

        df_final.loc[idx, features] = matched_row[features]

print("Fuzzy relajado terminado")


######### limpieza final #######

df_final = df_final.drop(columns=['artist_match','name_match'])

df_final.to_csv(OUTPUT_FINAL, index=False)


######### debug ##########

missing = df_final[df_final['valence'].isna()]
print(missing[['artist','name']].sample(30))

ts_artists = set(df_ts['artist_match'])
sp_artists = set(df_sp_ready['artist_match'])

common_artists = ts_artists.intersection(sp_artists)

print("Artistas TSORT:", len(ts_artists))
print("Artistas Spotify:", len(sp_artists))
print("Artistas en común:", len(common_artists))

missing = df_final[df_final['valence'].isna()]
print(missing[['artist','name']].sample(30))


################## Resultados #######################

intentos = len(df_final)
encontrados = df_final['valence'].notna().sum()

print("-"*30)
print("PROCESO COMPLETADO")
print(f"Total TSORT: {intentos}")
print(f"Matches encontrados: {encontrados} ({round((encontrados/intentos)*100,2)}%)")
print(f"Perdidas: {intentos-encontrados}")
print(f"Archivo final generado: {OUTPUT_FINAL}")